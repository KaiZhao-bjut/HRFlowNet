"""Compact forward sampling, complete action traces and a replaceable PB boundary."""
import copy
import math
import torch
from molgen.models.conditioning import ConditionBatch
from molgen.generation.environment import ACTION_SCHEMA_VERSION
from molgen.generation.backward import make_backward_probability
from molgen.generation.config import SamplingConfig
from molgen.generation.distributions import sample_compact
from molgen.generation.trajectory import record_step, render_route


class GFlowNetModel:
    def __init__(self, env, policy, logZ_model, *, max_steps=6, min_steps=0,
                 device=None, sampling_tau=0.0, pb_mode="none", pb_workers=1, pb_cache_size=65536,
                 owns_data_manager=False):
        if any(type(x) is not int for x in (min_steps, max_steps)) or not 0 <= min_steps <= max_steps or max_steps != env.max_steps:
            raise ValueError("模型/环境反应步数须一致")
        if not math.isfinite(sampling_tau) or not 0 <= sampling_tau < 1:
            raise ValueError("EMA tau 无效")
        self.env, self.policy, self.logZ_model = env, policy, logZ_model
        self.device = torch.device(device or env.device)
        self.min_steps, self.max_steps = min_steps, max_steps
        self.min_reaction_steps, self.max_reaction_steps = min_steps, max_steps
        self.sampling_tau, self.pb_mode = sampling_tau, pb_mode
        self.backward_probability = make_backward_probability(pb_mode, data_manager=env.dm,
            max_reaction_steps=max_steps, workers=pb_workers, cache_size=pb_cache_size)
        self.owns_data_manager = owns_data_manager
        self._max_mdp_steps = 3*max_steps + 4
        if sampling_tau:
            memo = {id(policy.dm): policy.dm}
            memo.update({id(getattr(policy, name)): getattr(policy, name) for name in policy.DATA_BUFFERS})
            self.sampling_policy = copy.deepcopy(policy, memo=memo)
            self.sampling_policy.requires_grad_(False)
            self.sampling_policy.eval()
            self.sampling_logZ = copy.deepcopy(logZ_model)
            self.sampling_logZ.requires_grad_(False)
        else:
            self.sampling_policy, self.sampling_logZ = policy, logZ_model

    @property
    def semantic_config(self):
        return dict(action_schema=ACTION_SCHEMA_VERSION, dataset_id=self.env.dm.dataset_id,
                    max_steps=self.max_steps, env_max_steps=self.env.max_steps, min_steps=self.min_steps,
                    minimum_policy=self.env.minimum_policy, pb_mode=self.pb_mode,
                    sampling_tau=self.sampling_tau, architecture=copy.deepcopy(self.policy.architecture),
                    num_objectives=self.logZ_model.num_objectives,
                    chemistry=self.env.dm.reaction_config.to_dict())

    def parameters(self):
        yield from self.policy.parameters()
        yield from self.logZ_model.parameters()


    def ema_update(self):
        if self.sampling_tau:
            with torch.no_grad():
                for source, target in ((self.policy, self.sampling_policy), (self.logZ_model, self.sampling_logZ)):
                    for current, averaged in zip(source.parameters(), target.parameters()):
                        averaged.mul_(self.sampling_tau).add_(current, alpha=1-self.sampling_tau)

    def close(self):
        try:
            self.backward_probability.close()
        finally:
            self.env.clear_cache()
            if self.owns_data_manager:
                self.env.dm.close()

    def _compute_final_log_pb_sum(self, trajectory):
        if self.backward_probability.mode != self.pb_mode:
            raise ValueError("后向概率实现与声明的模式不一致")
        result = self.backward_probability.log_prob(trajectory, device=self.device)
        if result.shape != (len(trajectory["final_mols"]),) or not torch.isfinite(result).all():
            raise ValueError("后向概率接口必须返回与样本对齐的有限向量")
        return result

    def sample_trajectories(self, n_trajectories, *, conditions=None, sampling=None, on_sampled=None):
        if type(n_trajectories) is not int or n_trajectories < 1:
            raise ValueError("batch size 须为正整数")
        conditions = conditions or ConditionBatch.default(n_trajectories, self.logZ_model.num_objectives, self.device)
        if not isinstance(conditions, ConditionBatch):
            raise TypeError("conditions 必须为 ConditionBatch，禁止单独拼接 beta")
        if len(conditions) != n_trajectories or conditions.weights.shape[1] != self.logZ_model.num_objectives or conditions.weights.device != self.device:
            raise ValueError("条件 batch/目标数/device 不匹配")
        conditions = ConditionBatch(conditions.weights, conditions.beta, conditions.policy_beta_bounds)
        if self.env.max_steps != self.max_steps:
            raise ValueError("运行期间模型/环境上限不一致")
        sampling = sampling or SamplingConfig()
        if not isinstance(sampling, SamplingConfig):
            raise TypeError("sampling 必须为 SamplingConfig")
        states = self.env.reset((n_trajectories,), conditions=conditions.policy_input, min_reaction_steps=self.min_steps)
        traces = [[] for _ in range(n_trajectories)]
        log_pf_steps = []
        for _ in range(self._max_mdp_steps):
            done = states.is_sink
            if bool(done.all()):
                break
            target = self.policy(states, cond=conditions.policy_input)
            if self.sampling_policy is self.policy:
                behavior = target
            else:
                with torch.no_grad():
                    behavior = self.sampling_policy(states, cond=conditions.policy_input)
            temperatures, epsilons = sampling.parameters_for(states.stage.cpu().tolist(), n_trajectories, self.device)
            chosen, log_pf, log_behavior = sample_compact(behavior, target, temperatures, epsilons, done)
            after = self.env.step(states, self.env.actions_from_tensor(chosen[:, None]))
            log_pf_steps.append(log_pf)
            old_counts, new_counts = states.reaction_steps, after.reaction_steps
            if ((new_counts < old_counts) | (new_counts > old_counts+1) | (new_counts > self.max_steps)).any():
                raise RuntimeError("反应计数不变量失效")
            actions = chosen.cpu().tolist()
            pf_values, behavior_values = log_pf.detach().cpu().tolist(), log_behavior.cpu().tolist()
            for i, finished in enumerate(done.cpu().tolist()):
                if not finished:
                    traces[i].append(record_step(self.env, states, after, i, actions[i], pf_values[i], behavior_values[i]))
            states = after
        if not bool(states.is_sink.all()):
            raise RuntimeError("MDP 上界内未能终止")
        result = dict(final_mols=states.mols, reaction_step_counts=states.reaction_steps,
                      terminal_reasons=states.terminal_reasons, errors=states.errors,
                      action_records=traces, trajectories=[render_route(t) for t in traces],
                      log_pf=log_pf_steps, conditions=conditions, sampling_config=sampling.to_dict(),
                      action_schema=ACTION_SCHEMA_VERSION, dataset_id=self.env.dm.dataset_id,
                      persistence_receipt=None)
        # A whole sampled batch is durable even if a future PB implementation fails.
        if on_sampled is not None:
            result["persistence_receipt"] = on_sampled(result)
        result["log_pb_sum"] = self._compute_final_log_pb_sum(result)
        return result

    def state_dict(self):
        result = dict(schema_version=4, semantic_config=self.semantic_config,
                      policy=self.policy.state_dict(), logZ=self.logZ_model.state_dict())
        if self.sampling_tau:
            result.update(sampling_policy=self.sampling_policy.state_dict(), sampling_logZ=self.sampling_logZ.state_dict())
        return result

    def load_state_dict(self, state):
        if state.get("schema_version") != 4 or state.get("semantic_config") != self.semantic_config:
            raise ValueError("模型/数据/动作/奖励相关语义不兼容；旧权重不能直接续训")
        self.policy.load_state_dict(state["policy"])
        self.logZ_model.load_state_dict(state["logZ"])
        if self.sampling_tau:
            self.sampling_policy.load_state_dict(state["sampling_policy"])
            self.sampling_logZ.load_state_dict(state["sampling_logZ"])
