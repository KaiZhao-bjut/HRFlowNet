"""Prepare a dataset from JSON or explicit options; command paths use cwd."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from molgen.data.preparation.config import PreparationConfig, load_config


def optional_limit(value):
    return None if value.lower() in {"all", "none"} else int(value)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path)
    for key in ("input", "templates", "output"):
        result.add_argument("--"+key, type=Path)
    for key in ("smiles-column", "id-column", "cluster-method"):
        result.add_argument("--"+key)
    for key in ("seed", "workers", "max-cluster-size", "kmeans-iterations", "cluster-threads"):
        result.add_argument("--"+key, type=int)
    for key in ("limit", "kmeans-sample"):
        result.add_argument("--"+key, type=optional_limit, default=argparse.SUPPRESS, help="Integer or all")
    result.add_argument("--cluster-representation", choices=["mean", "medoid"])
    for key in ("deduplicate-smiles", "allow-disconnected", "keep-work"):
        result.add_argument("--"+key, action=argparse.BooleanOptionalAction, default=None)
    result.add_argument("--dry-run", action="store_true", help="Validate/print, without chemistry imports or writes")
    return result


def configuration(args):
    overrides = {key: value for key, value in vars(args).items()
                 if key not in {"config", "dry_run"} and (value is not None or key in {"limit", "kmeans_sample"})}
    for key in ("input", "templates", "output"):
        if key in overrides:
            overrides[key] = overrides[key].expanduser().resolve()
    if args.config:
        config = replace(load_config(args.config, validate=False), **overrides)
    else:
        if not {"input", "templates", "output"} <= overrides.keys():
            raise ValueError("Provide --config or all of --input, --templates, --output")
        config = PreparationConfig(**overrides)
    return config.validate()


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    try:
        config = configuration(args)
    except (ValueError, TypeError, OSError) as error:
        command.error(str(error))
    if args.dry_run:
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    from molgen.data.preparation.pipeline import run
    run(config)
    return 0
