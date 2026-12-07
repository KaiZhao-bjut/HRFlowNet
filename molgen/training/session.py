"""Bound generation/scoring session; no optimizer or training loop."""
import torch
from molgen.generation.config import SamplingConfig
from molgen.models.conditioning import ConditionBatch
from molgen.storage.identity import make_run_configuration
from molgen.training.objective import trajectory_balance_loss
from molgen.generation.trajectory import smiles


class SamplingSession:
    def __init__(self, model, store, scorer, *, sampling=None):
        self.model, self.store, self.scorer = model, store, scorer
        self.sampling = sampling or SamplingConfig()
        self.configuration = make_run_configuration(model, scorer, self.sampling)
        if store.configuration != self.configuration:
            raise ValueError("结果库与模型/奖励/采样/实现配置不一致")

    @classmethod
    def create(cls, model, scorer, run_dir, *, sampling=None, resume=False):
        from molgen.storage.results import ResultStore
        sampling = sampling or SamplingConfig()
        store = ResultStore(run_dir, metadata=make_run_configuration(model, scorer, sampling), resume=resume)
        try:
            return cls(model, store, scorer, sampling=sampling)
        except BaseException:
            store.close()
            raise

    def close(self): self.store.close()

    def _check_configuration(self):
        # Recheck live semantic settings; source/runtime fingerprint is bound at construction.
        if (self.model.semantic_config != self.configuration["model"] or
            self.scorer.configuration != self.configuration["scoring"] or
            getattr(self.model, "training_configuration", None) != self.configuration["training"] or
            self.sampling.to_dict() != self.configuration["sampling"]):
            raise ValueError("会话配置在运行期间发生变化")

    def sample(self, iteration, n_trajectories, *, conditions=None):
        self._check_configuration()
        conditions = conditions or ConditionBatch.default(n_trajectories, self.model.logZ_model.num_objectives, self.model.device)
        receipt = None

        def persist(snapshot):
            nonlocal receipt
            counts = snapshot["reaction_step_counts"].cpu().tolist()
            inputs = snapshot["conditions"].weights.cpu().tolist()
            betas = snapshot["conditions"].beta.cpu().tolist()
            rows = [dict(smiles=smiles(mol), trajectory=snapshot["trajectories"][i],
                         action_records=snapshot["action_records"][i], reaction_count=counts[i],
                         terminal_reason=snapshot["terminal_reasons"][i], error=snapshot["errors"][i],
                         condition=inputs[i], beta=betas[i]) for i, mol in enumerate(snapshot["final_mols"])]
            receipt = self.store.record_sampled(iteration, rows)
            return receipt

        try:
            result = self.model.sample_trajectories(n_trajectories, conditions=conditions,
                sampling=self.sampling.at(iteration) if hasattr(self.sampling, "at") else self.sampling,
                on_sampled=persist)
            self.store.record_probabilities(result["persistence_receipt"], result["log_pb_sum"].detach().cpu().tolist())
            return result
        except BaseException as error:
            if receipt is not None:
                self._record_failure(receipt, error)
            raise

    def _record_failure(self, receipt, error):
        try:
            self.store.finish_batch(receipt, error=f"{type(error).__name__}: {error}")
        except Exception as journal_error:
            if hasattr(error, "add_note"):
                error.add_note(f"记录失败状态时出错: {journal_error}")

    def score(self, trajectory):
        self._check_configuration()
        receipt = trajectory["persistence_receipt"]
        if receipt is None:
            raise ValueError("评分前必须持久化")
        try:
            raw = self.scorer.raw_scorer(trajectory["final_mols"], batch_id=receipt)
            self.store.record_raw_scores(receipt, raw.records)
            result = self.scorer.transform(raw, trajectory["reaction_step_counts"], trajectory["conditions"])
            self.store.record_scores(receipt, result.records)
            return result
        except BaseException as error:
            self._record_failure(receipt, error)
            raise

    def loss(self, trajectory, scored):
        self._check_configuration()
        if scored.batch_id != trajectory["persistence_receipt"]:
            raise ValueError("奖励来自其他采样批次")
        conditions = trajectory["conditions"]
        if (not torch.equal(scored.condition_input, conditions.policy_input) or
            not torch.equal(scored.partition_input, conditions.partition_input)):
            raise ValueError("评分条件与轨迹条件不一致")
        log_z = self.model.logZ_model(conditions)
        return trajectory_balance_loss(trajectory["log_pf"], scored, log_z,
                                       log_pb_sum=trajectory["log_pb_sum"])
