"""Bounded training slots per GPU, frozen configurations and durable job states."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from molgen.common.io import write_json
from molgen.common.locking import FileLock
from molgen.experiments.planning import digest
from molgen.storage.identity import implementation_identity
from molgen.storage.checkpoints import checkpoint_reference
from molgen.config import read_json


def is_complete(job):
    root = Path(job["config"]["run_dir"])
    try:
        status = read_json(root/"status.json")
        saved = read_json(root/"resolved.json")
        same = all(saved.get(k) == v for k, v in job["config"].items() if k != "device")
        _, pointer = checkpoint_reference(root)
        return (same and status["state"] == "completed" and
                status["completed_iteration"] == job["config"]["training"]["iterations"]-1 and
                pointer["iteration"] == status["completed_iteration"] and status["checkpoint"] == pointer)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def select_gpus(value):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = (value or visible or "0").split(",")
    gpus = [gpu.strip() for gpu in gpus]
    if not gpus or any(not gpu or gpu == "-1" for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("Provide unique visible GPU IDs")
    if visible is not None and not set(gpus) <= {v.strip() for v in visible.split(",")}:
        raise ValueError("--gpus must be a subset of inherited CUDA_VISIBLE_DEVICES")
    return gpus


def training_slots(gpus, processes_per_gpu=1):
    """Resource assignment is separate from scientific job identity."""
    if (not isinstance(gpus, (list, tuple)) or not gpus or
            any(not isinstance(gpu, str) or not gpu or gpu != gpu.strip() or "," in gpu or gpu == "-1" for gpu in gpus) or
            len(set(gpus)) != len(gpus)):
        raise ValueError("Provide a nonempty list of unique GPU IDs/UUIDs")
    if isinstance(processes_per_gpu, dict):
        if set(processes_per_gpu) != set(gpus):
            raise ValueError("Per-GPU process counts must match the selected GPUs exactly")
        counts = processes_per_gpu
    else:
        counts = {gpu: processes_per_gpu for gpu in gpus}
    if any(type(count) is not int or count < 1 for count in counts.values()):
        raise ValueError("Processes per GPU must be positive integers")
    # Round-robin fills different devices before giving one GPU another process.
    return [(gpu, slot+1) for slot in range(max(counts.values())) for gpu in gpus if slot < counts[gpu]]


def _stop_children(active):
    for process, _, _, _ in active.values():
        if os.name == "posix":
            # The parent may already have exited while a docking child remains.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.terminate()
    deadline = time.monotonic()+15
    for process, _, log, _ in active.values():
        try:
            process.wait(timeout=max(.1, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait()
        finally:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            log.close()


def launch(plan, *, gpus, resume=False, max_retries=0, processes_per_gpu=1):
    slots = training_slots(gpus, processes_per_gpu)
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    root = Path(plan["output_root"])
    frozen = dict(plan, implementation=implementation_identity())
    with ExitStack() as resources:
        resources.enter_context(FileLock(root/".launcher.lock"))
        path = root/"study.resolved.json"
        if resume:
            if read_json(path) != frozen:
                raise ValueError("Study/configuration/implementation changed; use a new output root")
        else:
            if any(p.name != ".launcher.lock" for p in root.iterdir()):
                raise ValueError("New study requires an empty output root; use --resume explicitly")
            write_json(path, frozen)
        # All slots share one device lock, coordinating launchers under this account.
        for gpu in gpus:
            resources.enter_context(FileLock(Path.home()/".cache"/"molecular_training"/f"gpu-{digest(gpu)[:24]}.lock"))
        write_json(root/"scheduler.json", dict(slots=[dict(gpu=gpu, slot=slot) for gpu, slot in slots],
                                              max_retries=max_retries))
        states, queue, active = {}, [], {}
        for job in plan["jobs"]:
            config_path = root/"configs"/f"{job['id']}.json"
            write_json(config_path, job["config"])
            states[job["id"]] = dict(state="completed" if resume and is_complete(job) else "pending", attempts=0)
            if states[job["id"]]["state"] != "completed":
                queue.append(job)
        def persist():
            write_json(root/"jobs.json", states)
        def stop(signum, frame):
            raise KeyboardInterrupt(f"Signal {signum}")
        previous = signal.signal(signal.SIGTERM, stop)
        resources.callback(signal.signal, signal.SIGTERM, previous)
        persist()
        try:
            while queue or active:
                for gpu, slot in slots:
                    resource = (gpu, slot)
                    if not queue or resource in active:
                        continue
                    job = queue.pop(0)
                    state = states[job["id"]]
                    state["attempts"] += 1
                    run_dir = Path(job["config"]["run_dir"])
                    command = [sys.executable, str(Path(__file__).resolve().parents[2]/"train.py"),
                               "--config", str(root/"configs"/f"{job['id']}.json")]
                    if run_dir.exists() and any(p.name != ".writer.lock" for p in run_dir.iterdir()):
                        try:
                            checkpoint_reference(run_dir)
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            state.update(state="failed", error=f"No valid checkpoint; inspect run directory: {error}")
                            print(f"Cannot resume {job['id']}: {state['error']}", flush=True)
                            persist()
                            continue
                        command.append("--resume")
                    log_path = root/"logs"/f"{job['id']}.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log = log_path.open("a", encoding="utf-8")
                    environment = os.environ.copy()
                    environment.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
                    try:
                        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                            env=environment, shell=False, start_new_session=os.name == "posix")
                    except OSError as error:
                        log.close()
                        state.update(state="failed", error=f"{type(error).__name__}: {error}")
                        print(f"Failed to start {job['id']}: {state['error']}", flush=True)
                        if state["attempts"] <= max_retries:
                            state["state"] = "pending"
                            queue.append(job)
                        persist()
                        continue
                    except BaseException:
                        log.close()
                        raise
                    active[resource] = (process, job, log, time.monotonic())
                    state.pop("error", None)
                    state.update(state="running", gpu=gpu, slot=slot, pid=process.pid)
                    print(f"Started {job['id']} on GPU {gpu} slot {slot}; log={log_path}", flush=True)
                    persist()
                for resource, (process, job, log, begin) in list(active.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    log.close()
                    del active[resource]
                    state = states[job["id"]]
                    completed = code == 0 and is_complete(job)
                    if not completed and os.name == "posix":
                        # A failed training process must not leave docking descendants on its GPU.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    state.update(state="completed" if completed else "failed",
                                 exit_code=code, seconds=time.monotonic()-begin)
                    print(f"Finished {job['id']}: {state['state']} (exit={code})", flush=True)
                    if not completed and state["attempts"] <= max_retries:
                        state["state"] = "pending"
                        queue.append(job)
                    persist()
                if active:
                    time.sleep(.25)
        except BaseException:
            _stop_children(active)
            for _, job, _, _ in active.values():
                states[job["id"]]["state"] = "interrupted"
            persist()
            raise
        from molgen.experiments.summary import summarize_study
        summarize_study(root, details=False)
        return 0 if all(s["state"] == "completed" for s in states.values()) else 1
