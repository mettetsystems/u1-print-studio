"""Bounded subprocesses for the local studio and pipeline worker."""
import contextvars
import os
import signal
import subprocess
import time

cancel_event = contextvars.ContextVar("cancel_event", default=None)


def check_cancel():
    event = cancel_event.get()
    if event and event.is_set():
        raise InterruptedError("Cancelled by user")
    try:
        from gpu_coord import lease_lost
        if lease_lost():
            raise RuntimeError("GPU claim expired")
    except ImportError:
        pass


def timeout_for(stage):
    defaults = {"image": 1200, "recon": 600, "parts": 1800, "cad": 300}
    return max(1, int(os.getenv(f"U1_{stage.upper()}_TIMEOUT", defaults[stage])))


def run_stage(stage, args, **kwargs):
    """Run a stage with inherited or file-backed streams. Reap its process group on failure."""
    check_cancel()
    seconds = timeout_for(stage)
    deadline = time.monotonic() + seconds
    proc = subprocess.Popen(args, start_new_session=True, **kwargs)
    try:
        while True:
            check_cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{stage} timed out after {seconds}s")
            try:
                proc.wait(timeout=min(remaining, .25))
                return subprocess.CompletedProcess(args, proc.returncode)
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        stop_group(proc)
        raise


def stop_group(proc):
    """Terminate the process and any children it left in its session."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_model(stage, args, *, cwd, stdout, env):
    if os.getenv("U1_WARM_WORKERS") == "1":
        from model_worker import run_warm
        return run_warm(stage, args, cwd=cwd, stdout=stdout, env=env)
    return run_stage(stage, args, cwd=cwd, stdout=stdout, stderr=subprocess.STDOUT, env=env)
