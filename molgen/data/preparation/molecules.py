"""Streaming input, deterministic selection and audited chemical filtering."""
import csv
from collections import Counter
import sqlite3
import numpy as np
from rdkit import Chem

ATOMS = {"B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
BONDS = {Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC}


def input_rows(path, smiles_column, id_column):
    if path.suffix.lower() == ".sdf":
        with path.open("rb") as stream:
            for row_number, mol in enumerate(Chem.ForwardSDMolSupplier(stream), 1):
                if mol is None:
                    yield str(row_number), ""
                    continue
                mid = next((mol.GetProp(k) for k in (id_column, "Catalog_ID", "ID", "Catalog ID")
                            if mol.HasProp(k)), str(row_number))
                # Original SDF reader preferred the supplier's SMILES property.
                raw = next((mol.GetProp(k) for k in ("smiles", "SMILES") if mol.HasProp(k)), None)
                yield mid, raw if raw is not None else Chem.MolToSmiles(mol)
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or smiles_column not in reader.fieldnames:
                raise ValueError(f"输入 CSV 缺少 {smiles_column} 列")
            for number, row in enumerate(reader, 1):
                yield row.get(id_column) or str(number), row.get(smiles_column) or ""
    else:
        raise ValueError("输入文件仅支持 .csv 或 .sdf")


def prepare_molecules(config, roles, output, staging):
    patterns = [Chem.MolFromSmarts(s) for s in roles.values()]
    stats = Counter()
    database = sqlite3.connect(staging / "selection.sqlite")
    try:
        database.execute("CREATE TABLE mols (id TEXT PRIMARY KEY, smiles TEXT, source_row INTEGER)")
        database.execute("CREATE INDEX mol_smiles ON mols(smiles)")
        database.execute("CREATE TABLE aliases (id TEXT PRIMARY KEY, smiles TEXT NOT NULL)")
        database.execute("CREATE TABLE selected (id TEXT PRIMARY KEY)")
        for mid, raw in input_rows(config.input, config.smiles_column, config.id_column):
            stats["input"] += 1
            mid = str(mid).strip()
            if not mid:
                raise ValueError(f"第 {stats['input']} 条记录的 ID 为空")
            mol = Chem.MolFromSmiles(raw.strip(), replacements={"[2H]": "[H]"}) if raw.strip() else None
            if mol is None:
                stats["invalid"] += 1
                continue
            if any(a.GetSymbol() not in ATOMS for a in mol.GetAtoms()):
                stats["unsupported_atom"] += 1
                continue
            if any(b.GetBondType() not in BONDS for b in mol.GetBonds()):
                stats["unsupported_bond"] += 1
                continue
            if not config.allow_disconnected and len(Chem.GetMolFrags(mol)) != 1:
                stats["disconnected"] += 1
                continue
            if not any(mol.HasSubstructMatch(p) for p in patterns):
                stats["no_role"] += 1
                continue
            smi = Chem.MolToSmiles(mol, canonical=True)
            existing = database.execute("SELECT smiles FROM aliases WHERE id=?", (mid,)).fetchone()
            if existing and existing[0] != smi:
                raise ValueError(f"同一个 mol_id 对应不同分子: {mid}")
            if existing:
                stats["duplicate_id"] += 1
                continue
            database.execute("INSERT INTO aliases VALUES (?,?)", (mid, smi))
            if config.deduplicate_smiles and database.execute("SELECT 1 FROM mols WHERE smiles=? LIMIT 1", (smi,)).fetchone():
                stats["duplicate_smiles"] += 1
                continue
            database.execute("INSERT INTO mols VALUES (?,?,?)", (mid, smi, stats["input"]))
            stats["accepted"] += 1
            if stats["input"] % 10000 == 0:
                database.commit()
        database.commit()
        rows = database.execute("SELECT id, smiles FROM mols ORDER BY source_row")
        if config.limit and stats["accepted"] > config.limit:
            # Match filter.py: seeded permutation of the accepted input order.
            chosen = np.random.default_rng(config.seed).permutation(stats["accepted"])[:config.limit]
            wanted = set(chosen.tolist())
            selected = {i: row for i, row in enumerate(rows) if i in wanted}
            rows = (selected[int(i)] for i in chosen)
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["mol_id", "SMILES"])
            for row in rows:
                writer.writerow(row)
                if config.deduplicate_smiles:
                    database.execute("INSERT INTO selected VALUES (?)", (row[0],))
                stats["selected"] += 1
        if not stats["selected"]:
            raise ValueError("过滤后没有可用 building blocks")
        with (output.parent / "aliases.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["source_id", "mol_id"])
            # Only actual aliases of selected molecules are useful. Default
            # non-deduplicating builds have an empty mapping, not a second BB CSV.
            if config.deduplicate_smiles:
                writer.writerows(database.execute("""SELECT a.id,m.id FROM aliases a
                    JOIN mols m ON m.smiles=a.smiles JOIN selected s ON s.id=m.id
                    WHERE a.id != m.id ORDER BY a.id"""))
        return dict(stats)
    finally:
        database.close()
