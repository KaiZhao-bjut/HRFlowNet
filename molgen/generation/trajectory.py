"""Structured action records; text routes are derived from these records."""
from rdkit import Chem
from molgen.generation.state import Stage
from molgen.common.routes import render_route


def smiles(mol):
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None


def record_step(env, before, after, index, action, log_pf, log_behavior):
    stage, tid, order, cid, bi, steps = before.tensor[index].cpu().tolist()
    row = dict(stage=stage, action=int(action), before_smiles=smiles(before.mols[index]),
               after_smiles=smiles(after.mols[index]), reaction_count_before=steps,
               reaction_count_after=int(after.reaction_steps[index].item()),
               terminal_reason=after.terminal_reasons[index], error=after.errors[index],
               initial_role_before=before.initial_role_ids[index],
               initial_role_after=after.initial_role_ids[index],
               log_pf=float(log_pf), log_behavior=float(log_behavior))
    if stage in (Stage.REACTION, Stage.PARTNER_CLUSTER) and action == env.exit_idx:
        row["kind"] = "internal_jump"
    elif stage == Stage.INITIAL_CLUSTER or stage == Stage.PARTNER_CLUSTER:
        row.update(kind="select_cluster", cluster_id=action-env.cluster_start,
                   template_id=tid, order=order, bi_index=bi)
    elif stage == Stage.REACTION:
        template, selected_order = env.dm.get_bi_reaction_info(action-env.bi_start)
        row.update(kind="select_binary", template_id=template, order=selected_order, bi_index=action-env.bi_start)
    elif action == env.exit_idx:
        row["kind"] = "stop"
    elif env.uni_start <= action < env.uni_end:
        row.update(kind="unary", template_id=env.dm.uni_template_indices[action-env.uni_start])
    else:
        row.update(kind="initial_block" if before.mols[index] is None else "binary",
                   template_id=tid, order=order, bi_index=bi,
                   member=env.dm.get_cluster_member(cid, action-env.mol_start))
    return row


