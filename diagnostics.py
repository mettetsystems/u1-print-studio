"""Local read-only diagnostics. Benchmarks write only to temporary storage."""
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def doctor():
    python = ROOT / ".cad/bin/python"
    dependencies = "import cadquery, trimesh, mcp, langgraph.checkpoint.sqlite, manifold3d, starlette, PIL"
    ready = python.is_file() and not subprocess.call([python, "-c", dependencies])
    print("CPU dependencies:", "ready" if ready else "run make setup")
    print("Node:", shutil.which("node") or "missing (required for make test)")
    for name in (".text/bin/python", ".venv/bin/python", "models/TripoSR/model.ckpt",
                 ".partcrafter/bin/python", "models/PartCrafter", ".vllm/bin/python"):
        print(name, "present" if (ROOT / name).exists() else "optional, absent")
    if ready:
        check = subprocess.run([python, ROOT / "pod/mcp_freecad.py", "--test"],
                               capture_output=True, text=True, timeout=15)
        binary = json.loads(check.stdout).get("binary") if not check.returncode else None
        print("FreeCAD console:", binary or "optional, run make setup-freecad")
    if not ready or not shutil.which("node"):
        raise SystemExit(1)


def probe(service):
    name, port = service
    base = os.getenv(f"U1_{name}_URL", "http://127.0.0.1:" + os.getenv(f"U1_{name}_PORT", str(port)))
    start = time.monotonic()
    try:
        with urlopen(base.rstrip("/") + "/status", timeout=4) as reply:
            data = json.load(reply)
        fields = {k: data[k] for k in ("owner", "loaded", "busy", "backend", "active_jobs") if k in data}
        return f"{name} ready {1000*(time.monotonic() - start):.0f} ms {fields}"
    except (OSError, ValueError) as exc:
        return f"{name} unavailable ({exc})"


def status():
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(probe, [("PIPELINE", 47833), ("IMAGE", 47834), ("GPU", 47835)]):
            print(result)
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                print(line)
    if shutil.which("nvidia-smi"):
        try:
            subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                            "--format=csv"], timeout=5, check=True)
        except subprocess.SubprocessError as exc:
            print("GPU query unavailable:", exc)
    else:
        print("No nvidia-smi detected")


def benchmark():
    from pipeline_service import JobStore
    with tempfile.TemporaryDirectory() as tmp:
        store = JobStore(Path(tmp) / "bench.sqlite3")
        timings = []
        for n in range(500):
            start = time.perf_counter()
            store.save(dict(id=str(n), state="done", report={"payload": "a" * 4096}))
            assert store.get(str(n))["state"] == "done"
            timings.append((time.perf_counter() - start) * 1000)
        store.db.close()
        print(f"500 synthetic SQLite write/read pairs, 4 KiB each. Median {statistics.median(timings):.3f} ms, p95 {sorted(timings)[474]:.3f} ms")
    stages = {}
    for path in (ROOT / "data").glob("pipeline.log*"):
        for line in path.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
                if row["state"] not in ("failed", "cancelled"):
                    stages.setdefault(row["stage"], []).append(float(row["seconds"]))
            except (KeyError, ValueError, TypeError):
                continue
    for stage, samples in sorted(stages.items()):
        print(f"{stage}: {len(samples)} completed, median {statistics.median(samples):.2f} s")
    if not stages:
        print("No completed pipeline timings recorded yet.")


if __name__ == "__main__":
    {"doctor": doctor, "status": status, "benchmark": benchmark}[sys.argv[1]]()
