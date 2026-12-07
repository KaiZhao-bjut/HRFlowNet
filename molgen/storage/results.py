"""Single-writer SQLite journal; completed sample batches commit before scoring.

Use a local filesystem supporting SQLite/WAL and OS locks. An interruption may
lose an in-flight batch, but does not require training to finish before export.
"""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import uuid
import warnings

from molgen.common.io import atomic_open, write_json
from molgen.common.locking import FileLock
from molgen.common.routes import compact_actions, expand_actions, render_route
from molgen.storage.identity import fingerprint
from molgen.scoring.specs import checked_measurements, default_transform, finite, measured_values, reward_specs
from molgen.scoring.reporting import score_statistics

SCHEMA_VERSION = 4

# Raw finite measurements, before reward scaling, length decay or beta.
# A positive docking energy is still a measured value, even if reward rejects it.
RAW_SCORE_AGGREGATES = """COUNT(*) AS sample_count,
    COUNT(s.docking) AS raw_docking_count,
    AVG(s.docking) AS raw_docking_mean, MIN(s.docking) AS raw_docking_best,
    SUM(CASE WHEN s.docking < 0 THEN 1 ELSE 0 END) AS raw_docking_negative_count,
    AVG(CASE WHEN s.docking < 0 THEN s.docking END) AS raw_docking_negative_mean,
    COUNT(s.qed) AS raw_qed_count,
    AVG(s.qed) AS raw_qed_mean, MAX(s.qed) AS raw_qed_best"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _condition_matches(left, right):
    try:
        a, b = json.loads(left), json.loads(right)
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(
            math.isclose(x, y, rel_tol=0., abs_tol=1e-6) for x, y in zip(a, b))
    except (TypeError, ValueError):
        return False


def _now():
    return datetime.now(timezone.utc).isoformat()


def _route_text(legacy_text, actions):
    if legacy_text:
        return legacy_text
    records = json.loads(actions)
    return render_route(expand_actions(records)) if records else ""


def _expanded_actions(actions):
    return _json(expand_actions(json.loads(actions)))


def _raw_metric(raw_scores, docking, qed, name):
    if name == "docking":
        return docking
    if name == "qed":
        return qed
    return measured_values(json.loads(raw_scores)).get(name) if raw_scores else None


class ResultReader:
    """Read-only access, including while a writer is active."""

    def __init__(self, run_dir):
        self.root = Path(run_dir).resolve()
        self.results_dir = self.root / "results"
        self.path = self.results_dir / "molecules.sqlite"
        self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        try:
            self._check_schema()
        except BaseException:
            self.close()
            raise

    def _check_schema(self):
        row = self.db.execute("SELECT value FROM metadata WHERE key='run'").fetchone()
        if row is None or json.loads(row[0]).get("schema_version") != SCHEMA_VERSION:
            raise ValueError("不支持的结果库版本")
        payload = json.loads(row[0])
        if payload.get("configuration_fingerprint") != fingerprint(payload["configuration"]):
            raise ValueError("结果配置指纹不匹配")
        return row[0]

    @property
    def configuration(self):
        return json.loads(self._check_schema())["configuration"]

    @property
    def score_specs(self):
        reward = self.configuration.get("scoring", {}).get("reward")
        return reward_specs(reward) if reward is not None else ((), ())

    @property
    def objective_names(self):
        return tuple(spec.name for spec in self.score_specs[0])

    @property
    def metric_names(self):
        active, monitors = self.score_specs
        return tuple(spec.name for spec in active + monitors) or ("docking", "qed")

    def _extra_statistics(self, batch_id):
        names = [name for name in self.metric_names if name not in {"docking", "qed"}]
        if not names:
            return {}
        rows = (json.loads(raw) for (raw,) in self.db.execute(
            "SELECT raw_scores FROM samples WHERE batch=? AND raw_scores IS NOT NULL", (batch_id,)))
        return score_statistics(rows, names, detailed=True)

    def raw_score_summary(self, batch_id):
        """Summarize measured values independently of transformed reward status."""
        cursor = self.db.execute("SELECT "+RAW_SCORE_AGGREGATES+
                                 " FROM samples s WHERE s.batch=?", (batch_id,))
        return dict(zip((column[0] for column in cursor.description), cursor.fetchone()), **self._extra_statistics(batch_id))

    def iteration_scores(self, *, include_untrained=False):
        """One row per persisted batch; retried iterations retain their batch ID.

        By default exclude partial/failed/superseded batches from the trajectory
        of trained samples. Missing scores remain NULL and are never zero-filled.
        """
        where = "" if include_untrained else " WHERE b.phase='trained'"
        cursor = self.db.execute(
            "SELECT b.iteration, b.iteration+1 AS round, b.id AS batch, b.session, b.phase, "+
            RAW_SCORE_AGGREGATES+" FROM batches b JOIN samples s ON s.batch=b.id"+where+
            " GROUP BY b.id ORDER BY b.iteration, b.created_utc, b.id")
        fields = [column[0] for column in cursor.description]
        for row in cursor:
            result = dict(zip(fields, row))
            result.update(self._extra_statistics(result["batch"]))
            yield result

    def training_history(self):
        """Committed metrics for regenerating the small plotting CSV on resume."""
        cursor = self.db.execute("SELECT id,session,iteration,metrics FROM batches WHERE phase='trained' ORDER BY iteration,created_utc,id")
        for batch_id, session_id, iteration, metrics in cursor:
            if metrics is not None:
                values = json.loads(metrics)
                values.setdefault("iteration", iteration)
                yield batch_id, session_id, values

    def reward_summary(self, batch_id):
        """Mean weighted scalar after length/scale, before beta/log clipping.

        Includes failed samples' existing zero rewards; does not rescore or
        change the values used by the optimizer.
        """
        values = []
        for reward, condition in self.db.execute("SELECT reward,condition FROM samples WHERE batch=?", (batch_id,)):
            if reward is None or condition is None:
                continue
            vector, weights = json.loads(reward), json.loads(condition)
            if len(vector) != len(weights):
                raise ValueError("Recorded reward/condition dimensions differ")
            values.append(sum(value*weight for value, weight in zip(vector, weights)))
        return dict(scalar_reward_mean=sum(values)/len(values) if values else None)

    def export(self, mode=None, min_qed=None, top_n=100, *, ranking="properties", weights=None, beta=None,
               completed_iteration=None, reason="manual", keep_last=None, detail=None,
               property_name=None, descending=None):
        if detail is None:
            detail = "full" if reason == "manual" else "light"
        if detail not in {"light", "full"}:
            raise ValueError("detail must be light or full")
        if keep_last is not None and (type(keep_last) is not int or keep_last < 1):
            raise ValueError("keep_last must be a positive integer or null")
        if completed_iteration is not None and (type(completed_iteration) is not int or completed_iteration < -1):
            raise ValueError("completed_iteration must be an integer >= -1 or null")
        if reason not in {"manual", "periodic", "completed", "interrupted", "failed"}:
            raise ValueError("Invalid export reason")
        active, _ = self.score_specs
        objective_names = self.objective_names
        if mode is None:
            if not objective_names:
                mode = self.configuration.get("reward_mode", "sbdd")
            elif objective_names == ("docking", "qed") and all(
                    spec.transform == default_transform(spec.scorer, docking_scale=spec.transform.scale,
                                                        qed_scale=spec.transform.scale) for spec in active):
                mode = "sbdd"
            else:
                mode = "qed" if objective_names == ("qed",) else "objectives"
        if mode not in {"sbdd", "qed", "objectives"} or type(top_n) is not int or top_n <= 0:
            raise ValueError("导出参数无效")
        if min_qed is None and mode == "sbdd":
            min_qed = 0.5
        if min_qed is not None and (not math.isfinite(min_qed) or not 0 <= min_qed <= 1 or "qed" not in self.metric_names):
            raise ValueError("min_qed requires a measured QED in [0,1]")
        if ranking not in {"properties", "routes", "target"}:
            raise ValueError("ranking 须为 properties/routes/target")
        if ranking == "target" and (property_name is not None or descending is not None):
            raise ValueError("Target ranking uses recorded log_target; raw property options do not apply")
        if detail == "light" and (ranking != "properties" or weights is not None or beta is not None or
                                  property_name is not None or descending is not None):
            raise ValueError("Ranking options require a full analysis export")
        params = ()
        where = "status='scored' AND smiles IS NOT NULL"
        if mode == "sbdd":
            where += " AND docking < 0"
        if ranking == "target":
            expected_width = len(objective_names) if objective_names else 2 if mode == "sbdd" else 1
            if (not isinstance(weights, (list, tuple)) or len(weights) != expected_width or
                any(not math.isfinite(w) or w < 0 for w in weights) or
                not math.isclose(sum(weights), 1., abs_tol=1e-6) or
                beta is None or not math.isfinite(beta) or beta < 0):
                raise ValueError("目标榜须指定完整且合法的 weights/beta")
            self.db.create_function("condition_matches", 2, _condition_matches)
            where += " AND condition_matches(condition,?) AND abs(beta-?) <= 1e-6 AND log_target IS NOT NULL"
            params = (_json([float(w) for w in weights]), float(beta))
        elif weights is not None or beta is not None:
            raise ValueError("weights/beta 仅用于 target 榜")
        explicit_property = property_name is not None
        property_name = property_name or ("docking" if mode == "sbdd" else "qed" if mode == "qed" else objective_names[0] if objective_names else None)
        if property_name not in self.metric_names:
            raise ValueError("Ranking property must be a configured measurement")
        spec = next((v for v in active if v.name == property_name), None)
        explicit_order = descending is not None
        if descending is not None and type(descending) is not bool:
            raise ValueError("descending must be boolean or null")
        if descending is None:
            descending = (spec.transform.direction != "minimize") if spec else property_name != "docking"
        column = property_name if property_name in {"docking", "qed"} else "raw_"+property_name
        if explicit_property:
            where += f" AND {column} IS NOT NULL"
        property_order = column + (" DESC" if descending else " ASC")
        # Center-seeking objectives must rank by their utility, not raw magnitude.
        if not explicit_property and not explicit_order and spec is not None and spec.transform.kind == "gaussian":
            def utility(value):
                if value is None:
                    return None
                try:
                    return spec.transform.apply(value)
                except (ValueError, ArithmeticError):
                    return None
            self.db.create_function("objective_utility", 1, utility, deterministic=True)
            property_order = f"objective_utility({column}) DESC"
        # Unavailable monitor properties should sort after measured values.
        property_order = f"({column} IS NULL) ASC, " + property_order
        self.db.create_function("raw_metric", 4, _raw_metric, deterministic=True)
        extras = "".join(",raw_metric(s.raw_scores,s.docking,s.qed,'"+name+"') AS raw_"+name
                         for name in self.metric_names if name not in {"docking", "qed"})
        summary_extras = "".join(",raw_"+name for name in self.metric_names if name not in {"docking", "qed"})
        tie = "reaction_count ASC, trajectory ASC, iteration ASC, sample_index ASC, batch ASC"
        order = property_order + ", " + tie
        if ranking == "routes":
            order = "reaction_count ASC, " + property_order + ", " + tie
        elif ranking == "target":
            order = "log_target DESC, " + tie
        export_id = uuid.uuid4().hex
        export_dir = self.results_dir / "exports" / export_id
        export_dir.mkdir(parents=True)
        try:
            if detail == "light":
                # One narrow scan: no action JSON, route rendering, deduplication or ranks.
                base = ("SELECT s.batch,s.sample_index,b.iteration,b.iteration+1 AS round,b.session,b.phase,"
                        "s.smiles,s.docking,s.qed,s.reaction_count,s.condition,s.beta,s.reward,s.log_target,"
                        "s.status,s.terminal_reason,s.generation_error,s.error" + extras + " " +
                        "FROM samples s JOIN batches b ON b.id=s.batch ORDER BY s.rowid")
                queries = [("samples.csv", base, ())]
            else:
                self.db.create_function("route_text", 2, _route_text, deterministic=True)
                self.db.create_function("expanded_actions", 1, _expanded_actions, deterministic=True)
                columns = ("s.batch,s.sample_index,s.smiles,route_text(s.trajectory,s.action_records) AS trajectory,"
                           "s.reaction_count,s.condition,s.beta,s.status,s.terminal_reason,s.generation_error,"
                           "s.docking,s.qed,s.reward,s.error,expanded_actions(s.action_records) AS action_records,"
                           "s.log_pb,s.log_target,s.raw_scores,b.iteration,b.session,b.phase" + extras)
                base = "SELECT "+columns+" FROM samples s JOIN batches b ON b.id=s.batch"
                summary_columns = ("smiles,docking,qed,reaction_count,trajectory,condition,beta,log_target,"
                                   "status,batch,sample_index,iteration,session,phase" + summary_extras)
                ranked = f"""WITH ranked AS (SELECT *, ROW_NUMBER() OVER
                    (PARTITION BY smiles ORDER BY {order}) AS rank FROM ({base}) WHERE {where})
                    SELECT {summary_columns} FROM ranked WHERE rank=1"""
                route_ranked = f"""WITH ranked AS (SELECT *, ROW_NUMBER() OVER
                    (PARTITION BY smiles ORDER BY reaction_count ASC, {property_order}, trajectory ASC, batch, sample_index) AS rank
                    FROM ({base}) WHERE status='scored' AND smiles IS NOT NULL)
                    SELECT {summary_columns} FROM ranked WHERE rank=1 ORDER BY reaction_count, smiles"""
                queries = [
                    ("samples.csv", base + " ORDER BY b.created_utc,b.id,s.sample_index", ()),
                    ("unique_molecules.csv", ranked + f" ORDER BY {order}", params),
                    ("best_routes.csv", route_ranked, ()),
                    ("top_molecules.csv", ranked + (" AND qed > ?" if min_qed is not None else "") + f" ORDER BY {order} LIMIT ?",
                     params + ((min_qed, top_n) if min_qed is not None else (top_n,))),
                ]
            self.db.execute("BEGIN")
            try:
                for filename, query, arguments in queries:
                    cursor = self.db.execute(query, arguments)
                    with atomic_open(export_dir / filename, encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow([column[0] for column in cursor.description])
                        writer.writerows(cursor)
            finally:
                self.db.rollback()
            write_json(export_dir / "manifest.json", dict(created_utc=_now(), mode=mode, ranking=ranking,
                       detail=detail, files=[name for name, _, _ in queries],
                       top_n=top_n, min_qed=min_qed, weights=weights, beta=beta,
                       objectives=list(objective_names), metrics=list(self.metric_names),
                       property=property_name, descending=descending,
                       completed_iteration=completed_iteration, reason=reason,
                       configuration_fingerprint=fingerprint(self.configuration)))
            # Publish only after every CSV and its manifest have been written.
            write_json(self.results_dir / "latest_export.json", dict(directory=f"exports/{export_id}",
                       completed_iteration=completed_iteration, reason=reason))
            if keep_last is not None and reason != "manual":
                self._prune_exports(export_dir, keep_last)
            return export_dir
        except BaseException:
            # Remove only this export's incomplete directory. If publication
            # succeeded before a directory-fsync error, preserve the active target.
            published = False
            try:
                pointer = json.loads((self.results_dir/"latest_export.json").read_text(encoding="utf-8"))
                published = pointer.get("directory") == f"exports/{export_id}"
            except (OSError, ValueError):
                pass
            if not published and export_dir.resolve().parent == (self.results_dir/"exports").resolve():
                try:
                    shutil.rmtree(export_dir)
                except OSError as error:
                    warnings.warn(f"未完成 CSV 快照清理失败: {error}", RuntimeWarning)
            raise


    def _prune_exports(self, current, keep_last):
        """Retain automatic snapshots; manual exports and SQLite are untouched.

        Only complete, same-run UUID snapshots are eligible. A failed export
        never reaches here and cannot remove the last published snapshot.
        """
        root = (self.results_dir / "exports").resolve()
        if current.resolve().parent != root:
            raise ValueError("Export cleanup path escapes its root")
        candidates = []
        configuration_id = fingerprint(self.configuration)
        for path in root.iterdir():
            if not re.fullmatch(r"[0-9a-f]{32}", path.name) or path.is_symlink() or not path.is_dir():
                continue
            try:
                manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
                if (manifest.get("reason") not in {"periodic", "completed", "interrupted", "failed"} or
                        manifest.get("configuration_fingerprint") != configuration_id):
                    continue
                candidates.append((manifest["created_utc"], path))
            except (OSError, ValueError, KeyError):
                continue
        previous = sorted((item for item in candidates if item[1] != current), reverse=True)
        for _, path in previous[max(0, keep_last-1):]:
            # Resolved range and symlink guards above keep recursive removal
            # confined to generated snapshot directories in this results root.
            if path.resolve().parent != root:
                raise ValueError("Export cleanup path changed")
            try:
                shutil.rmtree(path)
            except OSError as error:
                warnings.warn(f"CSV 已发布，但旧快照清理失败: {path}: {error}", RuntimeWarning)

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ResultStore(ResultReader):
    """One store per run. Batch UUIDs prevent overwrites after resumed iterations."""

    def __init__(self, run_dir, *, metadata, resume=False):
        payload = _json({"schema_version": SCHEMA_VERSION, "configuration": metadata,
                         "configuration_fingerprint": fingerprint(metadata)})
        self.root = Path(run_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = None
        self._lock = FileLock(self.root / ".writer.lock")
        self._lock.__enter__()
        try:
            self.results_dir = self.root / "results"
            self.path = self.results_dir / "molecules.sqlite"
            if resume:
                if not self.path.is_file():
                    raise ValueError("恢复时结果库必须存在")
            else:
                if any(p.name != ".writer.lock" for p in self.root.iterdir()):
                    raise ValueError("新运行必须使用空目录；已有运行须显式 resume=True")
                self.results_dir.mkdir()
            self.db = sqlite3.connect(self.path, timeout=30)
            self.db.execute("PRAGMA foreign_keys=ON")
            if resume:
                if self._check_schema() != payload:
                    raise ValueError("恢复结果库的配置不一致；请使用新的 run_dir")
            else:
                self.db.executescript("""
                    CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE sessions (id TEXT PRIMARY KEY, created_utc TEXT NOT NULL);
                    CREATE TABLE batches (
                        id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions(id),
                        iteration INTEGER NOT NULL, phase TEXT NOT NULL, created_utc TEXT NOT NULL,
                        error TEXT, metrics TEXT);
                    CREATE TABLE samples (
                        batch TEXT NOT NULL REFERENCES batches(id), sample_index INTEGER NOT NULL,
                        smiles TEXT, trajectory TEXT NOT NULL, reaction_count INTEGER NOT NULL,
                        condition TEXT, beta REAL, status TEXT NOT NULL,
                        terminal_reason TEXT NOT NULL, generation_error TEXT,
                        docking REAL, qed REAL, reward TEXT, error TEXT,
                        action_records TEXT NOT NULL, log_pb REAL, log_target REAL, raw_scores TEXT,
                        PRIMARY KEY(batch,sample_index));
                    CREATE INDEX sample_smiles ON samples(smiles);
                    CREATE INDEX sample_status ON samples(status);
                """)
                with self.db:
                    self.db.execute("INSERT INTO metadata VALUES ('run',?)", (payload,))
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.session_id = uuid.uuid4().hex
            with self.db:
                self.db.execute("INSERT INTO sessions VALUES (?,?)", (self.session_id, _now()))
            write_json(self.root / "run.json", json.loads(payload))
        except BaseException:
            self.close()
            raise

    def record_sampled(self, iteration, records):
        """Commit all samples, including failures. Only JSON-compatible values."""
        records = list(records)
        if not records or type(iteration) is not int or iteration < 0:
            raise ValueError("记录必须非空且 iteration 为非负整数")
        batch_id, rows = uuid.uuid4().hex, []
        for index, record in enumerate(records):
            count, beta = record["reaction_count"], record.get("beta")
            if type(count) is not int or count < 0:
                raise ValueError("reaction_count 必须为非负整数")
            if beta is not None and (not math.isfinite(beta) or beta < 0):
                raise ValueError("beta 必须有限")
            smi = record.get("smiles") or None
            reason = record.get("terminal_reason", "stop" if smi else "invalid")
            if smi is not None and (not isinstance(smi, str) or reason not in {"stop", "max_steps", "dead_end", "below_minimum", "reaction_failed"}):
                raise ValueError("有效 SMILES 必须对应保留分子的终态")
            actions = record.get("action_records", [])
            # The existing v4 text column is a fallback for legacy/manual records.
            # New sampled routes have one canonical source: their compact actions.
            text = "" if actions else record.get("trajectory", "")
            rows.append((batch_id, index, smi, text, count,
                         _json(record.get("condition")), beta, "sampled" if smi else "invalid",
                         reason, record.get("error"), _json(compact_actions(actions))))
        with self.db:
            self.db.execute("INSERT INTO batches(id,session,iteration,phase,created_utc) VALUES (?,?,?,?,?)",
                            (batch_id, self.session_id, iteration, "sampled", _now()))
            self.db.executemany("""INSERT INTO samples
                (batch,sample_index,smiles,trajectory,reaction_count,condition,beta,status,terminal_reason,generation_error,action_records)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""", rows)
        return batch_id

    def supersede_after(self, completed_iteration):
        """Retain uncheckpointed samples but exclude their updates from progress."""
        with self.db:
            self.db.execute("UPDATE batches SET phase='superseded' WHERE iteration>?", (completed_iteration,))

    def record_probabilities(self, batch_id, log_pb):
        samples = self.db.execute("SELECT COUNT(*) FROM samples WHERE batch=?", (batch_id,)).fetchone()[0]
        phase = self.db.execute("SELECT phase FROM batches WHERE id=?", (batch_id,)).fetchone()
        if not phase or phase[0] != "sampled" or samples != len(log_pb):
            raise ValueError("PB 记录 batch 不匹配")
        if any(not math.isfinite(value) or value > 1e-7 for value in log_pb):
            raise ValueError("PB 必须为有限非正 log 概率")
        with self.db:
            self.db.executemany("UPDATE samples SET log_pb=? WHERE batch=? AND sample_index=?",
                                [(value, batch_id, i) for i, value in enumerate(log_pb)])

    def record_raw_scores(self, batch_id, records):
        """Commit untransformed values before a reward transform can fail."""
        records = list(records)
        batch = self.db.execute("SELECT phase FROM batches WHERE id=?", (batch_id,)).fetchone()
        size = self.db.execute("SELECT COUNT(*) FROM samples WHERE batch=?", (batch_id,)).fetchone()[0]
        if not batch or batch[0] != "sampled" or len(records) != size:
            raise ValueError("Raw score batch mismatch")
        rows = []
        for index, record in enumerate(records):
            if record["sample_index"] != index:
                raise ValueError("Raw score sample order mismatch")
            measurements = checked_measurements(record)
            rows.append((_json(record), measurements.get("docking"), measurements.get("qed"), batch_id, index))
        with self.db:
            self.db.executemany("UPDATE samples SET raw_scores=?, docking=?, qed=? WHERE batch=? AND sample_index=?", rows)
            self.db.execute("UPDATE batches SET phase='raw_scored' WHERE id=?", (batch_id,))

    def record_scores(self, batch_id, scores):
        """Attach scores to every original sample; failures keep their own rows."""
        scores = list(scores)
        batch = self.db.execute("SELECT phase FROM batches WHERE id=?", (batch_id,)).fetchone()
        samples = self.db.execute("SELECT smiles FROM samples WHERE batch=? ORDER BY sample_index", (batch_id,)).fetchall()
        if batch is None or batch[0] not in {"sampled", "raw_scored"} or len(scores) != len(samples):
            raise ValueError("批次不存在、已评分或评分数量不一致")
        rows = []
        objective_names = self.objective_names
        for index, (score, (smiles,)) in enumerate(zip(scores, samples)):
            measurements = checked_measurements(score)
            status = score["status"]
            if status not in {"scored", "docking_failed", "invalid", "scoring_failed"}:
                raise ValueError(f"不支持的评分状态: {status}")
            if (smiles is None) != (status == "invalid"):
                raise ValueError("无效分子与评分状态不一致")
            qed = measurements.get("qed")
            if qed is not None and not 0 <= qed <= 1:
                raise ValueError("QED 超出 [0,1]")
            if status == "scored" and (score.get("reward") is None or
                    (objective_names and any(measurements.get(name) is None for name in objective_names))):
                raise ValueError("成功评分必须提供所有优化目标的原始分数和 reward")
            finite(score.get("log_target"), "log_target")
            reward = score.get("reward")
            if not isinstance(reward, list) or not reward or any(finite(v, "reward") < 0 for v in reward):
                raise ValueError("reward 必须为非空有限非负数组")
            if objective_names and len(reward) != len(objective_names):
                raise ValueError("Reward width must match configured objectives")
            rows.append((status, measurements.get("docking"), qed, _json(score.get("reward")),
                         score.get("error"), score["log_target"], _json(score), batch_id, index))
        with self.db:
            self.db.executemany("""UPDATE samples SET status=?, docking=?, qed=?, reward=?, error=?, log_target=?, raw_scores=COALESCE(raw_scores,?)
                                   WHERE batch=? AND sample_index=?""", rows)
            self.db.execute("UPDATE batches SET phase='scored' WHERE id=?", (batch_id,))

    def finish_batch(self, batch_id, *, metrics=None, error=None):
        phase = self.db.execute("SELECT phase FROM batches WHERE id=?", (batch_id,)).fetchone()
        if phase is None or phase[0] not in ({"sampled", "raw_scored", "scored"} if error else {"scored"}):
            raise ValueError("批次不存在或不能从当前阶段结束")
        with self.db:
            self.db.execute("UPDATE batches SET phase=?, metrics=?, error=? WHERE id=?",
                            ("failed" if error else "trained", _json(metrics), error, batch_id))

    def close(self):
        super().close()
        if getattr(self, "_lock", None) is not None:
            self._lock.__exit__(None, None, None)
            self._lock = None
