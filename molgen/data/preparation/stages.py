"""Preparation stage boundaries; publication/locking belong to pipeline.py."""
from dataclasses import dataclass
from pathlib import Path
from molgen.common.io import write_json
from molgen.data.preparation.config import PreparationConfig


@dataclass
class BuildContext:
    config: PreparationConfig
    root: Path
    roles: dict | None = None
    selected: int | None = None
    membership: Path | None = None
    summary: dict | None = None


def templates_stage(context):
    import numpy as np
    from molgen.data.preparation.templates import parse_templates
    templates, roles, mask = parse_templates(context.config.templates)
    (context.root/"reactions/templates.txt").write_text("\n".join(templates)+"\n", encoding="utf-8")
    write_json(context.root/"reactions/roles.json", roles)
    np.save(context.root/"reactions/role_mask.npy", mask, allow_pickle=False)
    context.roles = roles


def molecules_stage(context):
    from molgen.data.preparation.molecules import prepare_molecules
    if context.roles is None:
        raise ValueError("Molecule selection requires parsed roles")
    stats = prepare_molecules(context.config, context.roles, context.root/"molecules/filtered.csv", context.root/"work")
    write_json(context.root/"molecules/filter_stats.json", stats)
    context.selected = stats["selected"]


def features_stage(context):
    from molgen.data.preparation.features import build_features
    if context.selected is None:
        raise ValueError("Features require selected molecules")
    build_features(context.root/"molecules/filtered.csv", context.selected, context.root/"molecules", context.config.workers)
    if not context.config.keep_work:
        (context.root/"molecules/filtered.csv").unlink()


def roles_stage(context):
    from molgen.data.preparation.roles import assign_roles
    if context.roles is None:
        raise ValueError("Role assignment requires parsed roles")
    membership, counts = assign_roles(context.root/"molecules/index.csv", context.roles,
        context.root/"work", context.root/"reactions/assignments.csv", context.config.workers)
    context.membership = membership
    write_json(context.root/"reactions/counts.json", counts)


def clusters_stage(context):
    from molgen.data.preparation.clusters import build_clusters
    if context.membership is None or context.roles is None:
        raise ValueError("Clustering requires role membership")
    write_json(context.root/"clusters/stats.json", build_clusters(context.config, context.root,
        context.membership, len(context.roles)))


def validation_stage(context):
    from molgen.data.preparation.validation import validate_prepared
    from molgen.data.preparation.indices import build_indices
    validation = validate_prepared(context.root)
    context.summary = build_indices(context.root)
    if context.summary["max_cluster_size"] > context.config.max_cluster_size:
        raise ValueError("簇大小超过配置上限")
    write_json(context.root/"validation.json", validation)


STAGES = (("templates", "解析反应模板", templates_stage),
          ("molecules", "清洗、去重和确定性抽样", molecules_stage),
          ("features", "计算分子特征", features_stage),
          ("roles", "匹配全部角色", roles_stage),
          ("clusters", "角色内聚类", clusters_stage),
          ("validation", "校验和构建索引", validation_stage))
