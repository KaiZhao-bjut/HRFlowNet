"""Raw-property summaries; never compare transformed rewards across studies."""
import csv
import json
from pathlib import Path
import sqlite3
from molgen.common.io import atomic_open
from molgen.config import read_json
from molgen.scoring.reporting import score_statistics


def training_counts(run_dir):
    """Cheap completion checks; no deduplication, sorting or Top-N analysis."""
    from molgen.storage.results import ResultReader
    with ResultReader(run_dir) as reader:
        total, generated, scored = reader.db.execute(
            "SELECT COUNT(*),SUM(s.smiles IS NOT NULL),SUM(s.status='scored') "
            "FROM samples s JOIN batches b ON b.id=s.batch WHERE b.phase='trained'").fetchone()
    return dict(trained_samples=total, generated_samples=generated or 0, scored_samples=scored or 0)


def summarize_run(run_dir, *, top_n=100):
    if type(top_n) is not int or top_n < 1:
        raise ValueError("top_n must be positive")
    path = (Path(run_dir)/"results"/"molecules.sqlite").resolve()
    db = sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)
    try:
        metadata = json.loads(db.execute("SELECT value FROM metadata WHERE key='run'").fetchone()[0])
        if metadata["schema_version"] != 4:
            raise ValueError("Expected result schema 4; use original CSV for legacy comparisons")
        # Superseded and partially updated batches remain in the journal, not in these denominators.
        base = "FROM samples s JOIN batches b ON b.id=s.batch WHERE b.phase='trained'"
        total, generated, scored = db.execute(
            "SELECT COUNT(*), SUM(s.smiles IS NOT NULL), SUM(s.status='scored') "+base).fetchone()
        valid = base+" AND s.status='scored' AND s.smiles IS NOT NULL"
        unique = "SELECT s.smiles, MAX(s.qed) AS qed, MIN(s.docking) AS docking, MIN(s.reaction_count) AS reaction_count "+valid+" GROUP BY s.smiles"
        count, mean_qed, mean_length = db.execute(
            "SELECT COUNT(*), AVG(qed), AVG(reaction_count) FROM ("+unique+")").fetchone()
        top_qed = db.execute("SELECT AVG(qed) FROM (SELECT qed FROM ("+unique+") ORDER BY qed DESC LIMIT ?)", (top_n,)).fetchone()[0]
        dock_n, top_dock = db.execute(
            "SELECT COUNT(*), AVG(docking) FROM (SELECT docking FROM ("+unique+
            ") WHERE docking < 0 AND qed > 0.5 ORDER BY docking ASC LIMIT ?)", (top_n,)).fetchone()
        failure_counts = dict(db.execute(
            "SELECT COALESCE(s.generation_error, s.status), COUNT(*) "+base+
            " AND s.status!='scored' GROUP BY COALESCE(s.generation_error, s.status)").fetchall())
        from molgen.storage.results import ResultReader
        with ResultReader(run_dir) as reader:
            names = reader.metric_names
            raw_rows = (json.loads(raw) if raw else dict(docking=docking, qed=qed)
                        for raw, docking, qed in db.execute("SELECT s.raw_scores,s.docking,s.qed "+base))
            raw_statistics = score_statistics(raw_rows, names, detailed=True)
            objectives = reader.objective_names
        return dict(trained_samples=total, generated_fraction=(generated or 0)/total if total else None,
                    scoring_success_fraction=(scored or 0)/total if total else None,
                    unique_scored=count, unique_fraction=count/scored if scored else None,
                    mean_unique_qed=mean_qed, mean_shortest_reaction_count=mean_length,
                    top_qed_mean=top_qed, top_docking_qed_gt_05_count=dock_n,
                    top_docking_qed_gt_05_mean=top_dock,
                    objectives=json.dumps(objectives),
                    raw_metric_statistics=json.dumps(raw_statistics, sort_keys=True, allow_nan=False),
                    failures=json.dumps(failure_counts, ensure_ascii=False, sort_keys=True))
    finally:
        db.close()


def summarize_study(root, *, details=True):
    root = Path(root)
    plan = read_json(root/"study.resolved.json")
    states = read_json(root/"jobs.json")
    rows = []
    for job in plan["jobs"]:
        row = dict(job=job["id"], target=job["target"], variant=job["variant"], seed=job["seed"],
                   state=states[job["id"]]["state"], error="", csv_export_error="")
        try:
            row.update(summarize_run(job["config"]["run_dir"]) if details else training_counts(job["config"]["run_dir"]))
            status = read_json(Path(job["config"]["run_dir"])/"status.json")
            row["csv_export_error"] = (status.get("csv_export") or {}).get("error") or ""
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
            row["error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with atomic_open(root/"summary.csv", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return root/"summary.csv"
