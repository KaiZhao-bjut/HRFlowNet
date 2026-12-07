"""Reaction roles and lossless position flags (R1=1, R2=2, unary=4)."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

R1, R2, UNARY = 1, 2, 4


def parse_templates(path):
    templates, roles, position_roles = [], {}, []
    with open(path, encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            reaction = AllChem.ReactionFromSmarts(text)
            if reaction is None:
                raise ValueError(f"无效模板，第 {line_number} 行")
            reaction.Initialize()
            _, errors = reaction.Validate()
            arity = reaction.GetNumReactantTemplates()
            if errors or arity not in (1, 2) or reaction.GetNumProductTemplates() < 1:
                raise ValueError(f"第 {line_number} 行必须是有效的 1/2 反应物、至少一个产物的模板")
            ids = []
            for i in range(arity):
                role = Chem.MolToSmarts(reaction.GetReactantTemplate(i))
                if role not in roles:
                    roles[role] = len(roles)
                ids.append(roles[role])
            position_roles.append(ids)
            templates.append(text)
    if not templates:
        raise ValueError("模板文件为空")
    mask = np.zeros((len(roles), len(templates)), dtype=np.uint8)
    for tid, ids in enumerate(position_roles):
        for position, rid in enumerate(ids):
            mask[rid, tid] |= UNARY if len(ids) == 1 else (R1, R2)[position]
    return templates, {rid: smarts for smarts, rid in roles.items()}, mask
