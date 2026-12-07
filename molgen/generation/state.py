"""Compact state batches; dense action masks are available for diagnostics."""
from enum import IntEnum
import torch
from rdkit import Chem


class Stage(IntEnum):
    TERMINAL = -2
    INITIAL_CLUSTER = -1
    REACTION = 0
    PARTNER_CLUSTER = 1
    MOLECULE = 2


class Column(IntEnum):
    STAGE = 0
    TEMPLATE = 1
    ORDER = 2
    CLUSTER = 3
    BI = 4
    REACTIONS = 5


class ReactionStates:
    s0 = torch.tensor([-1, -1, -1, -1, -1, 0], dtype=torch.long)
    n_actions = 2

    def __init__(self, tensor, *, legal_actions=None, conditions=None, mols=None,
                 terminal_reasons=None, errors=None, initial_role_ids=None, device=None):
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 2 or tensor.shape[1] != 6:
            raise ValueError("状态只支持 [batch,6]")
        if tensor.is_floating_point() and not torch.equal(tensor, tensor.round()):
            raise ValueError("状态列必须为整数")
        self.tensor = tensor.to(device=device or tensor.device, dtype=torch.long)
        self.conditions = conditions
        n = len(tensor)
        self.mols = [None] * n if mols is None else list(mols)
        self.terminal_reasons = [None] * n if terminal_reasons is None else list(terminal_reasons)
        self.errors = [None] * n if errors is None else list(errors)
        self.legal_actions = [()] * n if legal_actions is None else list(legal_actions)
        self.initial_role_ids = [-1] * n if initial_role_ids is None else list(initial_role_ids)
        if any(len(v) != n for v in (self.mols, self.terminal_reasons, self.errors, self.legal_actions, self.initial_role_ids)):
            raise ValueError("状态元数据未对齐")
        if any(type(role) is not int or role < -1 for role in self.initial_role_ids):
            raise ValueError("初始角色必须为非负整数或 -1")
        if conditions is not None and (conditions.ndim != 2 or len(conditions) != n or conditions.device != self.device):
            raise ValueError("状态条件 batch/device 不匹配")

    @property
    def device(self): return self.tensor.device
    @property
    def stage(self): return self.tensor[:, Column.STAGE]
    @property
    def selected_template(self): return self.tensor[:, Column.TEMPLATE]
    @property
    def selected_order(self): return self.tensor[:, Column.ORDER]
    @property
    def selected_cluster(self): return self.tensor[:, Column.CLUSTER]
    @property
    def bi_idx(self): return self.tensor[:, Column.BI]
    @property
    def reaction_steps(self): return self.tensor[:, Column.REACTIONS]
    @property
    def is_sink(self): return self.stage == Stage.TERMINAL

    @property
    def forward_masks(self):
        """Materialized only when an external caller explicitly requests it."""
        mask = torch.zeros((len(self), self.n_actions), dtype=torch.bool, device=self.device)
        for i, ids in enumerate(self.legal_actions):
            if len(ids):
                mask[i, torch.as_tensor(list(ids), device=self.device)] = True
        return mask

    def __len__(self): return len(self.mols)

    def _indices(self, index):
        if isinstance(index, tuple):
            raise IndexError("仅支持一维 batch")
        if isinstance(index, torch.Tensor):
            index = index.detach().cpu()
        return torch.arange(len(self))[index].reshape(-1).tolist()

    def __getitem__(self, index):
        ids = self._indices(index)
        chosen = torch.tensor(ids, dtype=torch.long, device=self.device)
        return type(self)(self.tensor[chosen], legal_actions=[self.legal_actions[i] for i in ids],
            conditions=self.conditions[chosen] if self.conditions is not None else None,
            mols=[self.mols[i] for i in ids], terminal_reasons=[self.terminal_reasons[i] for i in ids],
            errors=[self.errors[i] for i in ids], initial_role_ids=[self.initial_role_ids[i] for i in ids])

    def __setitem__(self, index, other):
        ids = self._indices(index)
        if type(self) is not type(other) or len(ids) != len(other) or self.device != other.device:
            raise ValueError("状态赋值类型/batch/device 不匹配")
        if (self.conditions is None) != (other.conditions is None):
            raise ValueError("状态条件不匹配")
        chosen = torch.tensor(ids, dtype=torch.long, device=self.device)
        self.tensor[chosen] = other.tensor
        if self.conditions is not None:
            self.conditions[chosen] = other.conditions
        for j, i in enumerate(ids):
            self.mols[i], self.terminal_reasons[i], self.errors[i], self.legal_actions[i] = (
                other.mols[j], other.terminal_reasons[j], other.errors[j], other.legal_actions[j])
            self.initial_role_ids[i] = other.initial_role_ids[j]

    def clone(self):
        return type(self)(self.tensor.clone(), legal_actions=self.legal_actions,
            conditions=self.conditions.clone() if self.conditions is not None else None,
            mols=[Chem.Mol(m) if m is not None else None for m in self.mols],
            terminal_reasons=self.terminal_reasons, errors=self.errors, initial_role_ids=self.initial_role_ids)

    def extend(self, other):
        if type(self) is not type(other) or self.device != other.device:
            raise ValueError("不能混合环境或设备")
        if (self.conditions is None) != (other.conditions is None):
            raise ValueError("条件不一致")
        self.tensor = torch.cat((self.tensor, other.tensor))
        if self.conditions is not None:
            self.conditions = torch.cat((self.conditions, other.conditions))
        for name in ("mols", "terminal_reasons", "errors", "legal_actions", "initial_role_ids"):
            getattr(self, name).extend(getattr(other, name))

    @classmethod
    def from_batch_shape(cls, batch_shape, *, conditions=None, device=None):
        shape = (batch_shape,) if isinstance(batch_shape, int) else tuple(batch_shape)
        if len(shape) != 1 or type(shape[0]) is not int or shape[0] < 0:
            raise ValueError("仅支持一维 batch")
        tensor = cls.s0.unsqueeze(0).repeat(shape[0], 1).to(device or "cpu")
        return cls(tensor, conditions=conditions)
