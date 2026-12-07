"""Atomic checkpoints including optimizer, scheduler and random state.

Call only at a fully completed optimizer boundary. Do not label a partially
updated model as the previous completed iteration after an OOM.
"""
import random
import re
import warnings
from pathlib import Path
from molgen.config import read_json
from molgen.storage.identity import make_run_configuration
from molgen.common.io import atomic_open, write_json, sha256_file, sync_directory


def save_checkpoint(path, *, model, optimizers, schedulers, iteration, scorer, sampling, completed_boundary, metadata=None):
    import numpy as np
    import torch
    if completed_boundary is not True or type(iteration) is not int or iteration < -1:
        raise ValueError("仅能保存完整 optimizer 边界；iteration=-1 表示尚未更新的初始化检查点")
    payload = {
        "schema_version": 4, "iteration": iteration, "metadata": metadata,
        "configuration": make_run_configuration(model, scorer, sampling),
        "component_types": _component_types(optimizers, schedulers),
        "model": model.state_dict(),
        "optimizers": {key: value.state_dict() for key, value in optimizers.items()},
        "schedulers": {key: value.state_dict() for key, value in schedulers.items()},
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
    }
    path = Path(path)
    pointer_path = path.parent / "latest.json"
    if pointer_path.exists() and read_json(pointer_path).get("file") == path.name:
        raise ValueError("不能原地写入当前检查点；请使用新轮次文件名，提交后自动清理旧文件")
    with atomic_open(path, "wb") as stream:
        torch.save(payload, stream)
    write_json(path.parent / "latest.json", {"file": path.name, "iteration": iteration, "sha256": sha256_file(path)})
    prune_checkpoints(path.parent, path)
    return path


def prune_checkpoints(directory, keep):
    """Called under the run writer lock, only AFTER publishing a durable pointer.

    Only generated iteration filenames are managed; arbitrary user model files
    are never deleted. Failure to reclaim space cannot invalidate the new save.
    """
    directory, keep = Path(directory).resolve(), Path(keep).resolve()
    if keep.parent != directory or not keep.is_file():
        raise ValueError("检查点清理范围无效")
    for path in directory.iterdir():
        if (path == keep or path.is_symlink() or not path.is_file() or
                not re.fullmatch(r"iteration-\d{8,}\.pt|\.iteration-\d{8,}\.pt\.[a-z0-9_]{8}", path.name)):
            continue
        try:
            path.unlink()
        except OSError as error:
            warnings.warn(f"最新检查点已保存，旧文件清理失败: {path}: {error}", RuntimeWarning)
    try:
        sync_directory(directory)
    except OSError as error:
        warnings.warn(f"旧检查点清理后的目录同步失败: {error}", RuntimeWarning)


def restore_checkpoint(path, *, model, optimizers, schedulers, scorer, sampling, expected_metadata=None, restore_rng=True):
    import numpy as np
    import torch
    configuration = make_run_configuration(model, scorer, sampling)
    # Only restore checkpoints produced by this project from a trusted source.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != 4 or payload["metadata"] != expected_metadata or payload["configuration"] != configuration:
        raise ValueError("检查点版本或数据/模型配置不一致；不能直接恢复")
    if set(payload["optimizers"]) != set(optimizers) or set(payload["schedulers"]) != set(schedulers):
        raise ValueError("优化器或调度器名称不一致")
    if payload["component_types"] != _component_types(optimizers, schedulers):
        raise ValueError("优化器/调度器类型不一致")
    # Fail common incompatibilities before mutating model/optimizer objects.
    _validate_model_state(model.state_dict(), payload["model"])
    for key, value in optimizers.items():
        expected, saved = value.state_dict()["param_groups"], payload["optimizers"][key]["param_groups"]
        if len(expected) != len(saved) or any(len(a["params"]) != len(b["params"]) for a, b in zip(expected, saved)):
            raise ValueError(f"优化器 {key} 的参数分组不一致")
    rng = payload["rng"]
    if restore_rng:
        random.Random().setstate(rng["python"])
        np.random.RandomState().set_state(rng["numpy"])
        torch.Generator(device="cpu").set_state(rng["torch"].cpu())
        expected_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if len(rng["cuda"] or []) != expected_cuda:
            raise ValueError("恢复随机状态需要相同可见 CUDA 设备数量；迁移设备请显式 restore_rng=False")
    model.load_state_dict(payload["model"])
    for key, value in optimizers.items():
        value.load_state_dict(payload["optimizers"][key])
    for key, value in schedulers.items():
        value.load_state_dict(payload["schedulers"][key])
    if restore_rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"]:
            torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
    return payload["iteration"] + 1


def _validate_model_state(expected, saved, prefix="model"):
    import torch
    if isinstance(expected, dict):
        if not isinstance(saved, dict) or set(expected) != set(saved):
            raise ValueError(f"{prefix} 的状态键不一致")
        for key in expected:
            _validate_model_state(expected[key], saved[key], f"{prefix}.{key}")
    elif isinstance(expected, torch.Tensor):
        if not isinstance(saved, torch.Tensor) or expected.shape != saved.shape or expected.dtype != saved.dtype:
            raise ValueError(f"{prefix} 的形状/类型不一致")
        if saved.is_floating_point() and not torch.isfinite(saved).all():
            raise ValueError(f"{prefix} 含 NaN/Inf")
    elif expected != saved:
        raise ValueError(f"{prefix} 的数据或版本标识不一致")


def _component_types(optimizers, schedulers):
    return {group: {key: type(value).__module__ + "." + type(value).__qualname__ for key, value in values.items()}
            for group, values in (("optimizers", optimizers), ("schedulers", schedulers))}


def checkpoint_reference(run_dir):
    root = Path(run_dir)/"checkpoints"
    pointer = read_json(root/"latest.json")
    name = pointer["file"]
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Invalid checkpoint filename")
    path = root/name
    if sha256_file(path) != pointer["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    return path, pointer
