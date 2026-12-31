"""Optional persistent CLI interpreter per model. Only used by the single pipeline worker."""
import atexit
import gc
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import threading
import time
import traceback

from stage_runtime import check_cancel, stop_group, timeout_for

_workers = {}
_lock = threading.Lock()


def _close(stage):
    worker = _workers.pop(stage, None)
    if worker:
        proc, channel, _, timer = worker
        if timer:
            timer.cancel()
        channel.close()
        if proc.poll() is None:
            stop_group(proc)


def _expire(stage, timer):
    with _lock:
        if stage in _workers and _workers[stage][3] is timer:
            _close(stage)


@atexit.register
def shutdown():
    with _lock:
        for stage in list(_workers):
            _close(stage)


def run_warm(stage, args, *, cwd, stdout, env):
    """Run trusted, locally installed vendor CLI in its own venv. Never replay failed jobs."""
    check_cancel()
    key = (args[0], args[1], str(cwd), env.get("CUDA_VISIBLE_DEVICES"))
    idle = max(1, int(os.getenv("U1_WORKER_IDLE", "120")))
    with _lock:
        worker = _workers.get(stage)
        if worker and (worker[0].poll() is not None or worker[2] != key):
            _close(stage)
            worker = None
        if not worker:
            channel, child = socket.socketpair()
            try:
                with child:
                    proc = subprocess.Popen([args[0], str(Path(__file__).resolve()), stage, str(child.fileno())],
                                            env=env, cwd=cwd, pass_fds=(child.fileno(),), start_new_session=True,
                                            stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT)
            except BaseException:
                channel.close()
                raise
            _workers[stage] = (proc, channel, key, None)
        else:
            proc, channel, _, timer = worker
            timer.cancel()
        try:
            deadline = time.monotonic() + timeout_for(stage)
            channel.settimeout(2)
            channel.sendall(json.dumps([args[1:], str(Path(stdout.name).resolve())]).encode() + b"\n")
            channel.settimeout(.25)
            while True:
                check_cancel()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{stage} worker timed out")
                try:
                    reply = channel.recv(1)
                    break
                except socket.timeout:
                    continue
            if reply not in (b"1", b"0"):
                raise RuntimeError(f"{stage} worker failed. See {stdout.name}")
            if reply == b"0":
                _close(stage)
            else:
                timer = threading.Timer(idle, lambda: _expire(stage, timer))
                timer.daemon = True
                _workers[stage] = (proc, channel, key, timer)
                timer.start()
            return subprocess.CompletedProcess(args, 0)
        except BaseException:
            _close(stage)
            raise


def _model_types(stage):
    if stage == "recon":
        from tsr.system import TSR
        return [TSR]
    from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
    from src.models.briarmbg import BriaRMBG
    return [PartCrafterPipeline, BriaRMBG]


def _cache_loader(cls, models):
    # Only these model factories are wrapped, in this isolated child. Vendor
    # scripts still own preprocessing, device placement, seeds and mesh export.
    factory = cls.from_pretrained

    def cached(*args, **kwargs):
        key = (cls, repr(args), repr(kwargs))
        if key not in models:
            models[key] = factory(*args, **kwargs)
        return models[key]

    cls.from_pretrained = staticmethod(cached)


def _memory_ok():
    def read_mb(path, field):
        for line in Path(path).read_text().splitlines():
            if line.startswith(field):
                return int(line.split()[1]) // 1024
        raise ValueError(field)

    try:
        available = read_mb("/proc/meminfo", "MemAvailable:")
        rss = read_mb("/proc/self/status", "VmRSS:")
        return available >= int(os.getenv("U1_WORKER_FREE_MB", "12000")) and rss < int(os.getenv("U1_WORKER_RSS_MB", "16000"))
    except (OSError, ValueError):
        return False


def serve(stage, channel):
    sys.path.insert(0, os.getcwd())
    models = {}
    with channel.makefile("rb") as requests:
        for line in requests:
            args, log = json.loads(line)
            with open(log, "ab") as stream:
                os.dup2(stream.fileno(), 1)
                os.dup2(stream.fileno(), 2)
            try:
                if not models:
                    for cls in _model_types(stage):
                        _cache_loader(cls, models)
                sys.argv = args
                runpy.run_path(args[0], run_name="__main__")
                # Never leave model weights on the GPU between claims.
                keep = bool(models) and _memory_ok()
                if keep:
                    try:
                        for model in models.values():
                            model.to("cpu")
                        gc.collect()
                        import torch
                        torch.cuda.empty_cache()
                        keep = _memory_ok()
                    except Exception:
                        traceback.print_exc()
                        keep = False
                sys.stdout.flush()
                sys.stderr.flush()
                channel.sendall(b"1" if keep else b"0")
                if not keep:
                    return
            except BaseException:
                traceback.print_exc()
                return


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[2])) as channel:
        serve(sys.argv[1], channel)
