"""One training run. A failed update never becomes a resumable checkpoint."""
from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import random
import signal
import time
from molgen.common.io import write_json
from molgen.config import validate_config
from molgen.storage.checkpoints import checkpoint_reference


def _training_identity(config):
    # Dataset and target contents are already bound by make_run_configuration.
    identity = {key: deepcopy(config[key]) for key in ("seed", "conditions", "training")}
    # Logging and CUDA allocator maintenance do not change the training target.
    for key in ("save_interval", "csv_interval", "csv_keep", "log_interval", "empty_cache_interval"):
        identity["training"].pop(key, None)
    return identity


def _maybe_empty_cuda_cache(device, completed_round, interval, progress):
    if device.type != "cuda" or not interval or completed_round % interval:
        return
    import torch
    with torch.cuda.device(device):
        # Drain prior work before timing this maintenance operation.
        torch.cuda.synchronize(device)
        allocated_before = torch.cuda.memory_allocated(device)
        reserved_before = torch.cuda.memory_reserved(device)
        started = time.monotonic()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        seconds = time.monotonic() - started
        allocated_after = torch.cuda.memory_allocated(device)
        reserved_after = torch.cuda.memory_reserved(device)
    progress.message(f"CUDA empty_cache | round={completed_round} | device={device} | "
                     f"allocated_MiB={allocated_before/2**20:.2f}->{allocated_after/2**20:.2f} | "
                     f"reserved_MiB={reserved_before/2**20:.2f}->{reserved_after/2**20:.2f} | "
                     f"seconds={seconds:.4f}")


def run_training(config, *, resume=False):
    import numpy as np
    import torch
    from molgen.generation.reactions import ReactionConfig
    from molgen.scoring.docking import RLFastDocking
    from molgen.scoring.transforms import RewardConfig
    from molgen.scoring.service import MolecularReward
    from molgen.training.assembly import ModelConfig, create_model
    from molgen.training.schedules import SamplingSchedule, sample_conditions
    from molgen.training.session import SamplingSession
    from molgen.training.objective import check_and_clip_gradients
    from molgen.training.logging import TrainingLog, summarize_scores
    from molgen.storage.checkpoints import save_checkpoint, restore_checkpoint, prune_checkpoints

    config = validate_config(config)
    root = Path(config["run_dir"])
    if root.exists() and not resume and any(p.name != ".writer.lock" for p in root.iterdir()):
        raise ValueError("New training requires an empty run directory")
    if resume and not (root/"resolved.json").is_file():
        raise ValueError("Resume requires the original resolved.json")
    train = config["training"]
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    with ExitStack() as resources:
        model_cfg = deepcopy(config["model"])
        model_cfg["chemistry"] = ReactionConfig(**model_cfg["chemistry"])
        reward_cfg = RewardConfig(**config["reward"])
        model = create_model(config["data_root"], ModelConfig(
            **model_cfg, num_objectives=len(reward_cfg.objective_names)), device=config["device"])
        resources.callback(model.close)
        model.training_configuration = _training_identity(config)
        model.policy.train()
        model.logZ_model.train()
        docking = None
        if config["docking"] is not None:
            docking = RLFastDocking(**config["docking"], log_dir=root/"logs"/"docking",
                                    device_id=model.device.index if model.device.type == "cuda" else None,
                                    log_mode=config["logging"]["docking_mode"],
                                    log_keep_batches=config["logging"]["docking_keep_batches"])
            resources.callback(docking.cleanup)
        scorer = MolecularReward(reward_cfg, docking=docking, device=model.device)
        schedule = SamplingSchedule(config["sampling"], train["iterations"])
        session = SamplingSession.create(model, scorer, root, sampling=schedule, resume=resume)
        resources.callback(session.close)
        progress = resources.enter_context(TrainingLog(root, train["iterations"], reward_cfg.metric_names))
        progress.message(f"{'恢复训练' if resume else '开始训练'} | batch={train['batch_size']} | "
                         f"seed={config['seed']} | step_decay={reward_cfg.step_decay} | "
                         f"PB={model_cfg['pb_mode']} | PB workers={model_cfg['pb_workers']} | "
                         f"反应次数={model_cfg['min_reaction_steps']}～{model_cfg['max_reaction_steps']} | "
                         f"优化目标={','.join(scorer.objective_names)} | "
                         f"观察指标={','.join(spec.name for spec in reward_cfg.monitor_metrics) or '无'}")
        optimizers = {
            "policy": torch.optim.Adam(model.policy.parameters(), lr=train["lr"], betas=(0.9, 0.999),
                                       weight_decay=train["weight_decay"], eps=1e-8),
            "logZ": torch.optim.Adam(model.logZ_model.parameters(), lr=train["z_lr"], betas=(0.9, 0.999),
                                     weight_decay=train["weight_decay"], eps=1e-8),
        }
        schedulers = {
            "policy": torch.optim.lr_scheduler.LambdaLR(optimizers["policy"], lambda step: 2**(-step/train["lr_decay"])),
            "logZ": torch.optim.lr_scheduler.LambdaLR(optimizers["logZ"], lambda step: 2**(-step/train["z_lr_decay"])),
        }
        checkpoint_args = dict(model=model, optimizers=optimizers, schedulers=schedulers, scorer=scorer, sampling=schedule)
        completed, receipt = -1, None
        ready = False
        export_info = None
        def status(state, **extra):
            write_json(root/"status.json", dict(state=state, completed_iteration=completed,
                       iterations=train["iterations"], time_unix=time.time(), csv_export=export_info, **extra))
        def export_results(reason):
            nonlocal export_info
            try:
                path = session.store.export(completed_iteration=completed, reason=reason,
                                            keep_last=train["csv_keep"])
                export_info = dict(directory=str(path), completed_iteration=completed, reason=reason, detail="light", error=None)
                progress.message(f"轻量分子CSV已更新 | 已完成轮次={completed+1} | 原因={reason} | {path}")
            except Exception as error:
                # A failed CSV must not discard an optimizer update or hide the
                # original interruption. The SQLite journal remains authoritative.
                export_info = dict(directory=None, completed_iteration=completed, reason=reason,
                                   error=f"{type(error).__name__}: {error}")
                progress.message(f"分子CSV导出失败：{export_info['error']}；完整分子记录仍在 SQLite")
        def checkpoint(iteration):
            path = save_checkpoint(root/"checkpoints"/f"iteration-{iteration+1:08d}.pt",
                                   iteration=iteration, completed_boundary=True, **checkpoint_args)
            progress.message(f"最新模型已保存 | 已完成轮次={iteration+1} | {path}")
            return path
        def stop(signum, frame):
            raise KeyboardInterrupt(f"Signal {signum}; resume from the last durable checkpoint")

        previous = signal.signal(signal.SIGTERM, stop)
        resources.callback(signal.signal, signal.SIGTERM, previous)
        try:
            write_json(root/"logs"/f"execution-{session.store.session_id}.json", dict(
                device=str(model.device), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                output_intervals={key: train[key] for key in ("save_interval", "csv_interval", "csv_keep", "log_interval")},
                empty_cache_interval=train["empty_cache_interval"],
                docking_workers=config["docking"]["n_workers"] if config["docking"] else None,
                logging=config["logging"]))
            if resume:
                path, pointer = checkpoint_reference(root)
                start = restore_checkpoint(path, **checkpoint_args)
                if start != pointer["iteration"]+1:
                    raise ValueError("Checkpoint pointer iteration mismatch")
                prune_checkpoints(path.parent, path)
                completed = start-1
                session.store.supersede_after(completed)
                progress.message(f"已恢复检查点 | 接下来为第 {start+1} 轮；未纳入检查点的批次保留为历史记录")
            else:
                start = 0
                write_json(root/"resolved.json", config)
                checkpoint(-1)
            progress.reset_metrics(session.store.training_history())
            ready = True
            status("running")
            for iteration in range(start, train["iterations"]):
                receipt = None
                begin = time.monotonic()
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                conditions = sample_conditions(config["conditions"], train["batch_size"],
                                               len(scorer.objective_names), model.device)
                trajectory = session.sample(iteration, train["batch_size"], conditions=conditions)
                receipt = trajectory["persistence_receipt"]
                scored = session.score(trajectory)
                loss, metrics = session.loss(trajectory, scored)
                lr_used = {name: opt.param_groups[0]["lr"] for name, opt in optimizers.items()}
                policy_norm = z_norm = 0.0
                # Match the original entrypoint: an exactly zero TB loss skips updates.
                if metrics["loss"] != 0.0:
                    loss.backward()
                    # Validate BOTH groups before either optimizer mutates parameters.
                    policy_norm = check_and_clip_gradients(model.policy.parameters(), train["grad_clip"])
                    z_norm = check_and_clip_gradients(model.logZ_model.parameters(), train["grad_clip"])
                    for optimizer in optimizers.values():
                        optimizer.step()
                    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                        raise FloatingPointError("Nonfinite parameters after optimizer update")
                    for scheduler in schedulers.values():
                        scheduler.step()
                    model.ema_update()
                completed = iteration
                metrics.update(iteration=iteration, seconds=time.monotonic()-begin,
                               policy_grad_norm=float(policy_norm), logZ_grad_norm=float(z_norm),
                               learning_rates=lr_used,
                               mean_reaction_count=float(trajectory["reaction_step_counts"].float().mean()),
                               floor_fraction=float((scored.log_targets <= reward_cfg.failure_log_reward).float().mean()),
                               mean_reward=float(scored.values.mean()))
                metrics.update(summarize_scores(scored.records, trajectory["conditions"].weights.detach().cpu().tolist()))
                session.store.finish_batch(receipt, metrics=metrics)
                progress.record(metrics, batch_id=receipt, session_id=session.store.session_id,
                                console=(iteration+1) % train["log_interval"] == 0 or iteration+1 == train["iterations"])
                receipt = None
                # Release autograd graphs before checkpointing or starting the next batch.
                del loss, scored, trajectory
                _maybe_empty_cuda_cache(model.device, iteration+1, train["empty_cache_interval"], progress)
                if (iteration+1) % train["save_interval"] == 0 or iteration+1 == train["iterations"]:
                    checkpoint(iteration)
                # Final export below also covers a last iteration not divisible by N.
                if train["csv_interval"] and (iteration+1) % train["csv_interval"] == 0 and iteration+1 < train["iterations"]:
                    export_results("periodic")
                status("running")
            export_results("completed")
            _, pointer = checkpoint_reference(root)
            status("completed", checkpoint=pointer, export_directory=export_info["directory"])
            progress.message(f"训练完成 | {completed+1}/{train['iterations']} 轮 | 指标见 logs/metrics.csv")
            return root
        except BaseException as error:
            progress.failure(error)
            if receipt is not None:
                session._record_failure(receipt, error)
            state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            if ready:
                export_results(state)
            try:
                status(state, error=f"{type(error).__name__}: {error}")
            except Exception as journal_error:
                if hasattr(error, "add_note"):
                    error.add_note(f"Status write failed: {journal_error}")
            # In particular, never save a model after a partially executed optimizer pair.
            raise
