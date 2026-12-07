"""Small raw-score aggregates shared by live logs and offline readers."""
from molgen.scoring.specs import measured_values


def score_statistics(records, names, *, detailed=False):
    totals = {name: [0, 0.0, None, None] for name in names}
    for row in records:
        for name, value in measured_values(row).items():
            if name not in totals or value is None:
                continue
            entry = totals[name]
            entry[0] += 1
            entry[1] += value
            if detailed:
                entry[2] = value if entry[2] is None else min(entry[2], value)
                entry[3] = value if entry[3] is None else max(entry[3], value)
    result = {}
    for name, (count, total, minimum, maximum) in totals.items():
        result[f"raw_{name}_count"] = count
        result[f"raw_{name}_mean"] = total/count if count else None
        if detailed:
            result[f"raw_{name}_min"] = minimum
            result[f"raw_{name}_max"] = maximum
    return result
