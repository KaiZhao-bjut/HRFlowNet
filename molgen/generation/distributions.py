"""Compact legal-action sampling with separate behavior and target probabilities."""
import torch
from dataclasses import dataclass
from collections.abc import Sequence


@dataclass
class CompactLogits:
    rows: list[torch.Tensor]
    action_ids: list[Sequence[int]]


def sample_compact(behavior, target, temperatures, epsilons, done):
    """Sample only legal actions; retain untempered target PF for TB."""
    size = len(target.rows)
    if not size or any(len(values) != size for values in (behavior.rows, behavior.action_ids, target.action_ids, temperatures, epsilons, done)):
        raise ValueError("紧凑分布 batch 不对齐")
    temperatures, epsilons = temperatures.float(), epsilons.float()
    if (not torch.isfinite(temperatures).all() or not torch.isfinite(epsilons).all() or
        (temperatures <= 0).any() or (epsilons < 0).any() or (epsilons > 1).any()):
        raise ValueError("温度或 epsilon 无效")
    actions, log_pf, log_behavior = [], [], []
    for i, (sample_row, train_row, ids) in enumerate(zip(behavior.rows, target.rows, target.action_ids)):
        behavior_ids = behavior.action_ids[i]
        if (not len(ids) or train_row.shape != (len(ids),) or sample_row.shape != train_row.shape or
            (behavior_ids is not ids and tuple(behavior_ids) != tuple(ids))):
            raise ValueError("目标与行为动作映射不一致")
        if not torch.isfinite(sample_row).all() or not torch.isfinite(train_row).all():
            raise FloatingPointError("合法动作 logits 含 NaN/Inf")
        with torch.no_grad():
            probs = torch.softmax(sample_row.float() / temperatures[i], dim=-1)
            probs = (1-epsilons[i])*probs + epsilons[i]/len(ids)
            if not torch.isfinite(probs).all():
                raise FloatingPointError("行为概率非有限")
            selected = int(torch.multinomial(probs, 1).item())
            log_behavior.append(probs[selected].log())
        actions.append(ids[selected])
        # Preserve Gfn_model.py's per-action numerical floor, before summing PF.
        log_pf.append(torch.log_softmax(train_row.float(), dim=-1)[selected].clamp(min=-80., max=0.)
                      if not done[i] else train_row.new_zeros(()))
    return (torch.tensor(actions, dtype=torch.long, device=temperatures.device),
            torch.stack(log_pf), torch.stack(log_behavior))
