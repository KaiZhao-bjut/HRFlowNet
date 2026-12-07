"""Self-contained scientific source checks; no project or chemistry imports."""
import ast
from copy import deepcopy
import hashlib


def reference_ast_digest(tree):
    """Use the frozen dump format, which omits empty AST list fields."""
    # Python 3.10/3.11 ast.dump includes empty lists; newer versions omit them.
    # Drop those fields from a copy so all interpreters hash the same structure.
    canonical = deepcopy(tree)
    for node in ast.walk(canonical):
        node._fields = tuple(name for name, value in ast.iter_fields(node) if value != [])
    return hashlib.sha256(ast.dump(canonical, include_attributes=False).encode()).hexdigest()


def audit(root, reference):
    errors, checks = [], []
    refs = reference["references"]

    def parse(path):
        return ast.parse((root/path).read_text(encoding="utf-8-sig"))

    def function(tree, name):
        return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)

    class StripDocs(ast.NodeTransformer):
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return None
            return self.generic_visit(node)

    def body(node):
        return ast.dump(StripDocs().visit(ast.Module(body=deepcopy(node.body), type_ignores=[])), include_attributes=False)

    for key, name in (("fast_refine", "refine_product"),):
        old = ast.parse(refs[key]["source"]).body[0]
        new = function(parse("molgen/generation/reactions.py"), name)
        if body(old) != body(new):
            errors.append(f"Original product cleanup body differs: {key}")
        else:
            checks.append(f"Exact original cleanup AST: {key}")

    # Compare the graph transformation against the frozen original definition.
    old = ast.parse(refs["graph_encoder"]["source"]).body[0]
    new = next(n for n in parse("molgen/models/graph_encoder.py").body
               if isinstance(n, ast.ClassDef) and n.name == "GraphTransformerEncoder")
    for name in ("_init_weights", "forward"):
        original_method = function(old, name)
        current_method = deepcopy(function(new, name))
        # Only new explicit condition-shape/finite validation is allowed.
        if name == "forward":
            class RemoveValidation(ast.NodeTransformer):
                def visit_If(self, node):
                    if len(node.body) == 1 and isinstance(node.body[0], ast.Raise):
                        return None
                    if ast.unparse(node.test) == 'self.cond_dim > 0 and cond is not None':
                        node.test = ast.parse('self.cond_dim > 0', mode='eval').body
                    return self.generic_visit(node)
            current_method = RemoveValidation().visit(current_method)
            original_method = RemoveValidation().visit(deepcopy(original_method))
        if body(original_method) != body(current_method):
            errors.append(f"Original graph encoder body differs: {name}")
        else:
            checks.append(f"Original graph encoder AST (input guards excluded): {name}")

    settings = next(n.value for n in parse("molgen/config.py").body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "DEFAULTS" for t in n.targets))
    current_defaults = ast.literal_eval(settings)
    # New execution controls do not alter the reviewed default (PB remains none).
    # Keep the frozen model/reward/optimizer references intact.
    if current_defaults["model"].pop("pb_workers", None) != 1 or current_defaults["model"].pop("pb_cache_size", None) != 65536:
        errors.append("Reverse search defaults must use one worker and a cache size of 65536")
    if current_defaults["training"].pop("empty_cache_interval", None) != 0:
        errors.append("CUDA cache maintenance must be opt-in by default")
    if current_defaults.pop("logging", None) != {"docking_mode": "errors", "docking_keep_batches": 20}:
        errors.append("Docking log defaults differ from the reference settings")
    if current_defaults["reward"].pop("objectives", "missing") is not None or current_defaults["reward"].pop("monitor_metrics", None) != []:
        errors.append("Default objective extension must preserve the preset and disable monitors")
    if current_defaults != reference["defaults"]:
        errors.append("Default configuration differs from the reference settings")
    else:
        checks.append("Model, reward, sampling and training defaults match the reference settings")
    for path, expected in reference["algorithm_ast_sha256"].items():
        tree = parse(path)
        if path == "molgen/scoring/transforms.py":
            # A configurable descriptor loop intentionally replaces the hardcoded
            # QED/docking loop. Keep the OLD hash, verify the frozen old source,
            # and compare the actual tensor/target calculation without exclusions.
            original = ast.parse((root/"tests/fixtures/reward_transform_before_objectives.txt").read_text(encoding="utf-8"))
            digest = reference_ast_digest(original)
            if digest != expected:
                errors.append("Frozen pre-extension reward source no longer matches the original baseline")
            old_call, new_call = function(original, "__call__"), function(tree, "__call__")
            def tail(call):
                start = next(i for i, n in enumerate(call.body) if isinstance(n, ast.Assign)
                             and any(isinstance(t, ast.Name) and t.id == "values" for t in n.targets))
                return ast.dump(ast.Module(body=call.body[start:], type_ignores=[]), include_attributes=False)
            if tail(old_call) != tail(new_call):
                errors.append("Reward tensor/weighted sum/beta/log/failure-floor calculation changed")
            def prefix(call):
                end = next(i for i, n in enumerate(call.body) if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "records" for t in n.targets))
                return ast.dump(ast.Module(body=call.body[:end], type_ignores=[]), include_attributes=False)
            if prefix(old_call) != prefix(new_call):
                errors.append("Reward input/order/count/device guards changed")
            unchanged = {"multiplier = self.config.scale * self.config.step_decay ** count",
                         "row['reward'] = [value * multiplier for value in properties]"}
            if any(sum(ast.unparse(n) == source for n in ast.walk(new_call)) != 1 for source in unchanged):
                errors.append("Original per-component scale and successful-reaction decay changed")
            specs = parse("molgen/scoring/specs.py")
            expected_default = ast.parse('''
def default_transform(scorer, *, docking_scale=0.1, qed_scale=1.0):
    if scorer == "docking":
        return TransformSpec(direction="minimize", scale=docking_scale, max_value=0, max_inclusive=False)
    if scorer == "qed":
        return TransformSpec(scale=qed_scale, min_value=0, max_value=1)
    return TransformSpec()
''').body[0]
            if body(function(specs, "default_transform")) != body(expected_default):
                errors.append("Default raw-score domains/directions/scales changed")
            mapping = "objectives = ['docking', 'qed'] if mode == 'sbdd' else ['qed']"
            if sum(ast.unparse(n) == mapping for n in ast.walk(function(specs, "resolve_specs"))) != 1:
                errors.append("Preset objective order changed")
            checks.append("Checked reward transforms, reaction-depth discount and objective order")
            continue
        if path == "molgen/data/preparation/clusters.py":
            # Only the explicit strategy seam is new. Reconstruct the old AST,
            # keeping the original frozen hash instead of blessing a new algorithm.
            builder = function(tree, "build_clusters")
            allowed = {
                "from molgen.data.preparation.strategies import resolve_method, method_identity",
                "splitter = resolve_method(config.cluster_method)",
                "stats['method'] = method_identity(splitter)",
            }
            found = {ast.unparse(n) for n in builder.body} & allowed
            if found != allowed:
                errors.append("Clustering method selection differs from the reference implementation")
            builder.body = [n for n in builder.body if ast.unparse(n) not in allowed]
            for node in ast.walk(builder):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "splitter":
                    node.func.id = "split_role"
            strategies = (root/"molgen/data/preparation/strategies.py").read_text(encoding="utf-8")
            if 'if value == "bisecting_kmeans":' not in strategies or "return split_role" not in strategies:
                errors.append("Default clustering must delegate to the original split_role")
            checks.append("Default clustering AST preserved after excluding strategy dispatch/provenance only")
        digest = reference_ast_digest(tree)
        if digest != expected:
            errors.append(f"Scientific source changed; review behavior before updating the baseline: {path}")
    checks.append("Data selection/features/clustering/routes, sampling, reward and objective AST checked")
    runner = parse("molgen/training/runner.py")
    loop = next(n for n in ast.walk(runner) if isinstance(n, ast.For)
                and isinstance(n.target, ast.Name) and n.target.id == "iteration")
    begin = next(i for i,n in enumerate(loop.body) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "conditions" for t in n.targets))
    end = next(i for i,n in enumerate(loop.body) if isinstance(n, ast.Delete))
    segment = ast.Module(body=loop.body[begin:end+1], type_ignores=[])
    # Only this observation-only addition is excluded; preserve the frozen
    # sampling/scoring/optimizer baseline instead of accepting a new hash.
    observation_calls = {
        "metrics.update(summarize_scores(scored.records, trajectory['conditions'].weights.detach().cpu().tolist()))",
        "progress.record(metrics, batch_id=receipt, session_id=session.store.session_id, console=(iteration + 1) % train['log_interval'] == 0 or iteration + 1 == train['iterations'])",
    }
    if any(sum(ast.unparse(node) == call for node in segment.body) != 1 for call in observation_calls):
        errors.append("Training metric collection differs from the reference implementation")
    segment.body = [node for node in segment.body if ast.unparse(node) not in observation_calls]
    digest = reference_ast_digest(segment)
    if digest != reference["training_update_ast_sha256"]:
        errors.append("Sampling/scoring/optimizer update body changed")
    else:
        checks.append("Sampling, scoring and optimizer updates match the reference implementation")
    for path, expected in reference["assets"].items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest() != expected:
            errors.append(f"Input asset changed: {path}")
    checks.append("Bundled reaction template hash checked")
    return dict(errors=errors, checks=checks, behavioral_tests="tests/test_reference_behavior.py")
