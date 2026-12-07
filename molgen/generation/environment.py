"""Compact reaction MDP; the first reaction retains the initial BB's role."""
from collections import OrderedDict
from dataclasses import dataclass
import torch
from rdkit import Chem
from molgen.generation.state import ReactionStates, Stage, Column
from molgen.generation.actions import ActionLayout

ACTION_SCHEMA_VERSION = 4
SUCCESS_TERMINALS = frozenset({"stop", "max_steps", "dead_end"})


@dataclass(frozen=True)
class ChemicalActions:
    tensor: torch.Tensor


class LRUCache:
    def __init__(self, maxsize=10000):
        if type(maxsize) is not int or maxsize < 1:
            raise ValueError("cache_size 必须为正整数")
        self.cache, self.maxsize = OrderedDict(), maxsize

    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]

    def put(self, key, value):
        self.cache[key] = value
        self.cache.move_to_end(key)
        while len(self.cache) > self.maxsize:
            self.cache.popitem(last=False)

    def clear(self): self.cache.clear()


class HierarchicalChemicalEnv:
    def __init__(self, data_manager, max_steps=12, device=None, cache_size=50000, *, minimum_policy="soft"):
        if type(max_steps) is not int or max_steps < 0 or minimum_policy not in {"strict", "soft"}:
            raise ValueError("反应上限或 minimum_policy 无效")
        self.dm, self.max_steps, self.minimum_policy = data_manager, max_steps, minimum_policy
        self.device = torch.device(device or "cpu")
        self.n_bi_reactions, self.n_uni = data_manager.n_bi_reactions, data_manager.n_uni_templates
        self.n_clusters, self.max_cluster_size = data_manager.n_clusters, data_manager.max_cluster_size
        self.layout = ActionLayout(self.n_bi_reactions, self.n_uni, self.n_clusters, self.max_cluster_size)
        self.layout.bind(self)
        self._role_cache, self._candidate_cache = LRUCache(cache_size), LRUCache(cache_size)
        self._cluster_sizes = [data_manager.get_cluster_size(i) for i in range(self.n_clusters)]
        self._bi_partners = [tuple(data_manager.get_valid_clusters_for_bi_reaction(i)) for i in range(self.n_bi_reactions)]
        if any(size < 1 or size > self.max_cluster_size for size in self._cluster_sizes):
            raise ValueError("簇大小无效")
        self.min_reaction_steps = 0
        self.States = type("EnvironmentStates", (ReactionStates,), {"n_actions": self.n_actions})

    def actions_from_tensor(self, tensor):
        if tensor.dtype not in {torch.int32, torch.int64}:
            raise ValueError("动作必须为整数")
        return ChemicalActions(tensor)

    def clear_cache(self):
        self._role_cache.clear()
        self._candidate_cache.clear()

    def _candidates(self, mol, initial_role_id=-1):
        if initial_role_id >= 0:
            roles = (initial_role_id,)
        else:
            key = Chem.MolToSmiles(mol)
            roles = self._role_cache.get(key)
            if roles is None:
                roles = tuple(sorted(self.dm.get_matching_roles(mol)))
                self._role_cache.put(key, roles)
        result = self._candidate_cache.get(roles)
        if result is None:
            bi, uni = self.dm.get_candidate_reactions(roles)
            result = (tuple(sorted(bi)), tuple(sorted(uni)))
            self._candidate_cache.put(roles, result)
        return result

    def reset(self, batch_shape=None, *, conditions=None, min_reaction_steps=0):
        if type(min_reaction_steps) is not int or not 0 <= min_reaction_steps <= self.max_steps:
            raise ValueError("最小反应次数超出范围")
        self.min_reaction_steps = min_reaction_steps
        states = self.States.from_batch_shape((1,) if batch_shape is None else batch_shape,
            conditions=conditions, device=self.device)
        self.update_masks(states)
        return states

    def update_masks(self, states):
        """Refresh compact action sets; never allocate batch x total_actions."""
        actions = []
        for i, (stage, tid, order, cid, bi, steps) in enumerate(states.tensor.cpu().tolist()):
            initial_role = states.initial_role_ids[i]
            if stage != Stage.TERMINAL:
                if states.mols[i] is not None and steps == 0 and initial_role < 0:
                    raise ValueError("首次反应前缺少初始角色")
                if initial_role >= 0 and (states.mols[i] is None or steps != 0):
                    raise ValueError("初始角色约束只能用于首次反应前的分子")
            if stage == Stage.TERMINAL:
                ids = ()
            elif stage == Stage.INITIAL_CLUSTER:
                ids = range(self.cluster_start, self.cluster_end)
            elif stage == Stage.REACTION:
                if steps >= self.max_steps:
                    ids = (self.exit_idx,)
                else:
                    bis, _ = self._candidates(states.mols[i], initial_role)
                    ids = tuple(self.bi_start + b for b in bis) or (self.exit_idx,)
            elif stage == Stage.PARTNER_CLUSTER:
                ids = tuple(self.cluster_start + c for c in self._bi_partners[bi]) or (self.exit_idx,)
            elif stage == Stage.MOLECULE:
                if states.mols[i] is not None and steps >= self.max_steps:
                    ids = (self.exit_idx,)
                else:
                    unis = self._candidates(states.mols[i], initial_role)[1] if states.mols[i] is not None else ()
                    ids = tuple(self.uni_start + u for u in unis)
                    if 0 <= cid < self.n_clusters:
                        ids += tuple(range(self.mol_start, self.mol_start + self._cluster_sizes[cid]))
                    if states.mols[i] is not None and (steps >= self.min_reaction_steps or not ids):
                        ids += (self.exit_idx,)
            else:
                raise ValueError(f"未知阶段: {stage}")
            if stage != Stage.TERMINAL and not ids:
                raise ValueError("活跃状态没有合法动作")
            actions.append(ids)
        states.legal_actions = actions

    def step(self, states, actions):
        chosen = actions.tensor.reshape(-1).detach().cpu().tolist()
        if len(chosen) != len(states):
            raise ValueError("动作 batch 不匹配")
        result = states.clone()
        for i, action in enumerate(chosen):
            stage, tid, order, cid, bi, steps = states.tensor[i].cpu().tolist()
            if stage == Stage.TERMINAL:
                continue
            if action not in states.legal_actions[i]:
                raise ValueError(f"非法动作: sample={i}, stage={stage}, action={action}")
            if stage == Stage.INITIAL_CLUSTER:
                result.tensor[i, :5] = torch.tensor([Stage.MOLECULE, -1, -1, action-self.cluster_start, -1], device=self.device)
                continue
            if stage == Stage.PARTNER_CLUSTER:
                if action == self.exit_idx:
                    result.tensor[i, :5] = torch.tensor([Stage.MOLECULE, -1, -1, -1, -1], device=self.device)
                else:
                    result.tensor[i, Column.STAGE] = Stage.MOLECULE
                    result.tensor[i, Column.CLUSTER] = action-self.cluster_start
                continue
            if stage == Stage.REACTION:
                if action == self.exit_idx:
                    # Internal deterministic jump, not a terminal stop.
                    result.tensor[i, :5] = torch.tensor([Stage.MOLECULE, -1, -1, -1, -1], device=self.device)
                    continue
                tid, order = self.dm.get_bi_reaction_info(action-self.bi_start)
                result.tensor[i, :5] = torch.tensor([Stage.PARTNER_CLUSTER, tid, order, -1, action-self.bi_start], device=self.device)
                continue
            if action == self.exit_idx:
                reason = "max_steps" if steps >= self.max_steps else (
                    "dead_end" if len(states.legal_actions[i]) == 1 else "stop")
                below = steps < self.min_reaction_steps
                self._terminate(result, i, "below_minimum" if below else reason,
                                keep_molecule=not below or self.minimum_policy == "soft")
                continue
            unary = self.uni_start <= action < self.uni_end
            if unary:
                tid = self.dm.uni_template_indices[action-self.uni_start]
                reaction = self.dm.execute_reaction(states.mols[i], None, tid, is_unimolecular=True)
            else:
                member = self.dm.get_cluster_member(cid, action-self.mol_start)
                partner = Chem.MolFromSmiles(member["smiles"])
                if partner is None:
                    raise ValueError("已验证切块无法解析")
                if states.mols[i] is None:
                    role = member["role_id"]
                    if type(role) is not int or role < 0:
                        raise ValueError("初始切块缺少有效角色")
                    result.mols[i] = partner
                    result.initial_role_ids[i] = role
                    result.tensor[i, :5] = torch.tensor([Stage.REACTION, -1, -1, -1, -1], device=self.device)
                    continue
                pair = (states.mols[i], partner) if order == 1 else (partner, states.mols[i])
                reaction = self.dm.execute_reaction(*pair, tid)
            if reaction.status == "success":
                if steps >= self.max_steps:
                    raise RuntimeError("反应超过上限")
                result.mols[i] = reaction.molecule
                result.tensor[i, :5] = torch.tensor([Stage.REACTION, -1, -1, -1, -1], device=self.device)
                result.tensor[i, Column.REACTIONS] = steps + 1
                result.initial_role_ids[i] = -1
            else:
                # Original unary failure retained the current molecule; binary
                # failure discarded it. Neither counts as a successful reaction.
                self._terminate(result, i, "reaction_failed", keep_molecule=unary,
                                error=f"{reaction.status}: {reaction.error or ''}")
        self.update_masks(result)
        return result

    @staticmethod
    def _terminate(states, i, reason, *, keep_molecule=False, error=None):
        states.tensor[i, :5] = torch.tensor([Stage.TERMINAL, -1, -1, -1, -1], device=states.device)
        states.initial_role_ids[i] = -1
        if not keep_molecule:
            states.mols[i] = None
        states.terminal_reasons[i], states.errors[i] = reason, error
