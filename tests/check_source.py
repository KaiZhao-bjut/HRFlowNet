"""Standard-library source audit only; never imports or runs project modules."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD_ROOTS = {"common", "data", "preparation", "chemistry", "env", "model",
             "sampling", "reward", "training", "experiments", "gfn"}
ROOT_FILES = {".gitignore", "LICENSE", "README.md", "prepare_data.py", "train.py", "score_reference.py"}
ROOT_DIRS = {"molgen", "configs", "assets", "docs", "tests", "scripts"}


def module_path(name):
    candidate = ROOT.joinpath(*name.split("."))
    return candidate/"__init__.py" if candidate.is_dir() else candidate.with_suffix(".py")


def exported_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                names.update(item.id for item in ast.walk(target) if isinstance(item, ast.Name))
    return names


def main():
    reference = json.loads((ROOT/"tests/reference_behavior.json").read_text(encoding="utf-8"))
    errors, trees = [], {}
    for name, entry in reference["references"].items():
        try:
            ast.parse(entry["source"])
        except SyntaxError as error:
            errors.append(f"Reference source: {name}: {error}")
    files = sorted(ROOT.rglob("*.py"))
    for path in files:
        try:
            trees[path.relative_to(ROOT).as_posix()] = ast.parse(path.read_text(encoding="utf-8-sig"))
        except SyntaxError as error:
            errors.append(f"Syntax: {path.relative_to(ROOT)}:{error.lineno}: {error.msg}")
    for relative, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                errors.append(f"Bare except: {relative}:{node.lineno}")
            imports = [(a.name, []) for a in node.names] if isinstance(node, ast.Import) else (
                [(node.module or "", node.names)] if isinstance(node, ast.ImportFrom) else [])
            for name, symbols in imports:
                if name.split(".")[0] in OLD_ROOTS:
                    errors.append(f"Obsolete import: {relative}:{node.lineno}: {name}")
                if name == "molgen" or name.startswith("molgen."):
                    path = module_path(name)
                    key = path.relative_to(ROOT).as_posix()
                    if key not in trees:
                        errors.append(f"Missing module: {relative}:{node.lineno}: {name}")
                    else:
                        exports = exported_names(trees[key])
                        for symbol in symbols:
                            if symbol.name != "*" and symbol.name not in exports and not (path.parent/(symbol.name+".py")).exists():
                                errors.append(f"Missing symbol: {relative}:{node.lineno}: {name}.{symbol.name}")
                elif name.startswith("test_") and not (ROOT/"tests"/(name+".py")).is_file():
                    errors.append(f"Missing test helper: {name}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("molgen.") and " " not in node.value:
                parts = node.value.split(".")
                if not any(module_path(".".join(parts[:n])).is_file() for n in range(len(parts), 1, -1)):
                    errors.append(f"Unresolved mock/import string: {relative}:{node.lineno}: {node.value}")
    root_files = {p.name for p in ROOT.iterdir() if p.is_file()}
    root_dirs = {p.name for p in ROOT.iterdir() if p.is_dir()}-{"__pycache__", ".git", "outputs", ".pytest_cache"}
    if root_files != ROOT_FILES or root_dirs != ROOT_DIRS:
        errors.append("Root layout differs from the documented project files and directories")
    workflow_scripts = {"test_training.py", "train_adrb2_full.py", "validate_target.py", "train_pdbqt.py"}
    if {p.name for p in (ROOT/"scripts").iterdir() if p.name != "__pycache__"} != workflow_scripts:
        errors.append("Unexpected workflow script layout")
    standalone = trees.get("scripts/validate_target.py")
    if standalone:
        for node in ast.walk(standalone):
            modules = [item.name for item in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(name == "molgen" or name.startswith("molgen.") for name in modules):
                errors.append("Target validator must remain independently copyable; no molgen imports")
    # Embedded child-process programs are source too: parse without executing.
    for name in sorted("scripts/"+name for name in workflow_scripts):
        for node in trees.get(name, ast.Module(body=[], type_ignores=[])).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.endswith("_CODE") for t in node.targets):
                try:
                    ast.parse(ast.literal_eval(node.value))
                except (SyntaxError, ValueError) as error:
                    errors.append(f"Embedded child source in {name}: {error}")
    for p in (ROOT/"configs").rglob("*.json"):
        try:
            payload = json.loads(p.read_text(encoding="utf-8-sig"))
            if p.parent.name == "experiments":
                references = [payload["base_config"]]+[t for t in payload.get("targets", []) if t is not None]
            elif p.parent == ROOT/"configs":
                references = [payload["target"]] if payload.get("target") else []
            else:
                references = []
            for value in references:
                if not (p.parent/value).is_file():
                    errors.append(f"Missing config reference: {p.relative_to(ROOT)} -> {value}")
        except (ValueError, KeyError) as error:
            errors.append(f"Configuration: {p.relative_to(ROOT)}: {error}")

    # Dynamic **config calls also need a schema/signature check without imports.
    docking_defaults = next(ast.literal_eval(n.value) for n in trees["molgen/config.py"].body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DOCKING_DEFAULTS" for t in n.targets))
    engine = next(n for n in trees["molgen/scoring/docking.py"].body
                  if isinstance(n, ast.ClassDef) and n.name == "RLFastDocking")
    constructor = next(n for n in engine.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    accepted = {a.arg for a in constructor.args.args+constructor.args.kwonlyargs}
    if set(docking_defaults)-accepted:
        errors.append("Docking configuration keys do not match engine constructor")
    reward_declaration = next(n for n in trees["molgen/scoring/transforms.py"].body
                              if isinstance(n, ast.ClassDef) and n.name == "RewardConfig")
    reward_fields = {n.target.id for n in reward_declaration.body if isinstance(n, ast.AnnAssign)}
    defaults = next(ast.literal_eval(n.value) for n in trees["molgen/config.py"].body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEFAULTS" for t in n.targets))
    if set(defaults["reward"]) != reward_fields:
        errors.append("Reward configuration keys do not match RewardConfig")
    for p in (ROOT/"configs/targets").glob("*.json"):
        target = json.loads(p.read_text(encoding="utf-8"))
        if set(target.get("docking", {}))-set(docking_defaults):
            errors.append(f"Unknown docking keys in {p.name}")
    builtin_declaration = next(n.value for n in trees["molgen/scoring/specs.py"].body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "BUILTIN_METRICS" for t in n.targets))
    builtin_names = ast.literal_eval(builtin_declaration.args[0])
    implementations = next(n.value for n in trees["molgen/scoring/metrics.py"].body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "BUILTINS" for t in n.targets))
    if {ast.literal_eval(key) for key in implementations.keys} != builtin_names-{"docking"}:
        errors.append("Built-in metric declarations and raw implementations disagree")

    # Check the full import closure of the command modules, without importing them.
    closures = {}
    for entry in ("prepare_data.py", "train.py", "score_reference.py", "scripts/train_pdbqt.py"):
        pending, visited, external = [entry], set(), set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            for node in trees[current].body:
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                for name in modules:
                    if name == "molgen" or name.startswith("molgen."):
                        path = module_path(name)
                        key = path.relative_to(ROOT).as_posix()
                        if key in trees:
                            pending.append(key)
                        for parent in path.parents:
                            if parent == ROOT:
                                break
                            init = parent/"__init__.py"
                            if init.is_file():
                                pending.append(init.relative_to(ROOT).as_posix())
                    else:
                        external.add(name.split(".")[0])
        forbidden = external & {"torch", "rdkit", "numpy", "faiss", "subprocess"}
        if forbidden:
            errors.append(f"Heavy import in {entry} pre-run closure: {sorted(forbidden)}")
        closures[entry] = dict(local_modules=sorted(visited), external_modules=sorted(external))

    from runpy import run_path
    audit = run_path(str(ROOT/"tests/check_reference.py"))["audit"]
    reference_audit = audit(ROOT, reference)
    errors.extend(reference_audit["errors"])
    result = dict(passed=not errors,
                  method="AST/JSON/hash reads within this project only; no project imports or runtime tests",
                  python_files=len(files), root_directories=sorted(root_dirs), root_files=sorted(root_files),
                  test_methods=sum(isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
                                   for k,t in trees.items() if k.startswith("tests/test_") for n in ast.walk(t)),
                  source_errors=errors, cli_import_closures=closures,
                  reference_audit=reference_audit, runtime_validation="NOT RUN")
    (ROOT/"docs/static_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "cli_import_closures"}, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
