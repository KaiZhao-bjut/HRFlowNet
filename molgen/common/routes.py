"""Lossless action storage and derived route text, without chemistry imports."""


def compact_actions(records):
    """Omit only SMILES equal to the preceding state; keep explicit changes."""
    result, previous = [], None
    for source in records:
        row = dict(source)
        if "before_smiles" in row and "after_smiles" in row:
            before, after = row["before_smiles"], row["after_smiles"]
            if before == previous:
                del row["before_smiles"]
            if after == before:
                del row["after_smiles"]
            previous = after
        result.append(row)
    return result


def expand_actions(records):
    """Read both historical full action records and compact records."""
    result, previous = [], None
    for source in records:
        row = dict(source)
        before = row.get("before_smiles", previous)
        after = row.get("after_smiles", before)
        row.update(before_smiles=before, after_smiles=after)
        result.append(row)
        previous = after
    return result


def render_route(records):
    return " -> ".join(
        f"{r['kind']}:{r['after_smiles']}" for r in records
        if r["kind"] == "initial_block" or r["reaction_count_after"] > r["reaction_count_before"]
    )
