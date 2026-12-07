"""Trajectory-balance objective and conditional partition model, without a runner."""
import math
import torch
from torch import nn


class ConditionalLogZ(nn.Module):
    def __init__(self, num_objectives, hidden_dim=128):
        super().__init__()
        if type(num_objectives) is not int or num_objectives < 1 or hidden_dim < 1:
            raise ValueError("logZ 维度无效")
        self.num_objectives = num_objectives
        self.net = nn.Sequential(nn.Linear(num_objectives + 1, hidden_dim), nn.LeakyReLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, conditions):
        from molgen.models.conditioning import ConditionBatch
        if not isinstance(conditions, ConditionBatch) or conditions.weights.shape[1] != self.num_objectives:
            raise ValueError("logZ 需要相同的 ConditionBatch")
        return self.net(conditions.partition_input).squeeze(-1)


def trajectory_balance_loss(log_pf, scored, log_z, *, log_pb_sum):
    """Consume the scorer's explicit target; no second independent beta/weight input."""
    if not log_pf or scored.values.ndim != 2 or not len(scored.values):
        raise ValueError("TB 输入为空")
    shape = scored.values.shape[:1]
    if any(t.shape != shape for t in (log_z, log_pb_sum, scored.failed_mask, scored.log_targets, *log_pf)):
        raise ValueError("TB batch 形状不一致")
    if any(not torch.isfinite(t).all() for t in (log_z, log_pb_sum, scored.log_targets, *log_pf)):
        raise FloatingPointError("TB 输入含 NaN/Inf")
    pf = torch.stack(log_pf).sum(0)
    residual = log_z + pf - log_pb_sum - scored.log_targets
    loss = residual.square().mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("TB loss 非有限")
    return loss, dict(loss=loss.detach().item(), failed_fraction=scored.failed_mask.float().mean().item(),
                      mean_log_pf=pf.detach().mean().item(), mean_log_reward=scored.log_targets.mean().item())


def check_and_clip_gradients(parameters, max_norm):
    """Call after backward (and AMP unscale), before optimizer.step."""
    if not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("max_norm 须为有限正数")
    parameters = [p for p in parameters if p.grad is not None]
    if not parameters:
        raise RuntimeError("没有梯度，不能执行参数更新")
    return torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
