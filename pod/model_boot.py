"""Check for an RTX 5090, start vLLM with Qwen3-32B Q4_K_M, or prompt for a frontier API key."""
import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpu_assign import find_5090, list_gpus  # noqa: E402

FRONTIER = ROOT / ".u1-frontier.json"
VLLM_PORT = int(os.environ.get("U1_VLLM_PORT", "8000"))
PIDFILE = Path("/tmp/u1-vllm.pid")
LOG = Path("/tmp/u1-vllm.log")


def find_qwen_gguf():
    env = os.environ.get("U1_QWEN_GGUF", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    roots = [
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-32B-GGUF",
        ROOT / "models",
        Path.home() / ".cache/llama.cpp",
    ]
    for folder in roots:
        if not folder.exists():
            continue
        matches = sorted(folder.rglob("Qwen3-32B-Q4_K_M.gguf"))
        for path in matches:
            if path.is_file() and path.stat().st_size > 1_000_000_000:
                return path.resolve()
    return None


def find_tokenizer():
    env = os.environ.get("U1_QWEN_TOKENIZER", "").strip()
    if env and Path(env).exists():
        return env
    local = ROOT / "models/Qwen3-32B"
    if (local / "tokenizer.json").is_file() or (local / "tokenizer_config.json").is_file():
        return str(local)
    cache = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-32B/snapshots"
    if cache.is_dir():
        for snap in sorted(cache.iterdir()):
            if (snap / "tokenizer_config.json").is_file():
                return str(snap)
    return "Qwen/Qwen3-32B"


def vllm_bin():
    local = ROOT / ".vllm/bin/vllm"
    if local.is_file():
        return str(local)
    return None


def vllm_ready():
    try:
        with urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=1.5) as response:
            return response.status == 200
    except Exception:
        return False


def start_vllm(gpu, gguf):
    binary = vllm_bin()
    if not binary:
        subprocess.run(["bash", str(ROOT / "setup-vllm.sh")], cwd=ROOT, check=True)
        binary = vllm_bin()
    if not binary:
        raise RuntimeError("vLLM is not installed. Run make setup-vllm or accept vLLM in make install.")
    if vllm_ready():
        return {"started": False, "url": f"http://127.0.0.1:{VLLM_PORT}"}
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    tokenizer = find_tokenizer()
    cmd = [
        binary, "serve", str(gguf),
        "--tokenizer", tokenizer,
        "--hf-config-path", tokenizer if Path(str(tokenizer)).exists() else "Qwen/Qwen3-32B",
        "--host", "127.0.0.1",
        "--port", str(VLLM_PORT),
        "--served-model-name", "Qwen3-32B-Q4_K_M",
        "--max-model-len", os.environ.get("U1_VLLM_MAX_LEN", "8192"),
    ]
    LOG.write_text("", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=LOG.open("a"), stderr=subprocess.STDOUT)
    PIDFILE.write_text(str(proc.pid), encoding="utf-8")
    for _ in range(180):
        if vllm_ready():
            return {"started": True, "url": f"http://127.0.0.1:{VLLM_PORT}", "pid": proc.pid}
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited. See {LOG}")
        time.sleep(1)
    raise RuntimeError(f"vLLM did not become ready. See {LOG}")


def save_frontier(api_key, base_url, model):
    payload = {
        "base_url": base_url.rstrip("/"),
        "model": model,
        "api_key": api_key,
    }
    FRONTIER.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(FRONTIER, 0o600)
    return payload


def load_frontier():
    if FRONTIER.is_file():
        return json.loads(FRONTIER.read_text(encoding="utf-8"))
    key = os.environ.get("U1_FRONTIER_API_KEY", "").strip()
    if not key:
        return None
    return {
        "base_url": os.environ.get("U1_FRONTIER_URL", "https://api.openai.com").rstrip("/"),
        "model": os.environ.get("U1_FRONTIER_MODEL", "gpt-4.1"),
        "api_key": key,
    }


def prompt_frontier():
    existing = load_frontier()
    if existing:
        return existing
    if not sys.stdin.isatty() and not os.environ.get("U1_FRONTIER_API_KEY"):
        raise RuntimeError("No suitable 5090. Set U1_FRONTIER_API_KEY or run make pod in a terminal to enter a frontier API key.")
    print("No local 5090 runtime is available. Enter a frontier model API key for the pod sandbox.")
    key = os.environ.get("U1_FRONTIER_API_KEY") or getpass.getpass("Frontier API key: ")
    if not key.strip():
        raise RuntimeError("A frontier API key is required when no suitable 5090 is available.")
    base = os.environ.get("U1_FRONTIER_URL") or input("Frontier API base URL [https://api.openai.com]: ").strip() or "https://api.openai.com"
    model = os.environ.get("U1_FRONTIER_MODEL") or input("Frontier model name [gpt-4.1]: ").strip() or "gpt-4.1"
    return save_frontier(key.strip(), base, model)


def write_sandbox(report):
    path = ROOT / "pod" / "sandbox.json"
    safe = {
        "sandbox": "pod",
        "mode": report.get("mode"),
        "tools": "local",
        "files": "local",
        "model": "local-vllm" if report.get("mode") == "vllm" else "frontier",
        "endpoint": (report.get("vllm") or {}).get("url") or (report.get("frontier") or {}).get("base_url"),
        "served_model": "Qwen3-32B-Q4_K_M" if report.get("mode") == "vllm" else (report.get("frontier") or {}).get("model"),
    }
    path.write_text(json.dumps(safe, indent=2) + "\n", encoding="utf-8")
    return safe


def boot():
    gpus = list_gpus()
    gpu = find_5090(gpus)
    report = {"gpus": gpus, "gpu_5090": gpu, "mode": None, "sandbox": "pod"}
    if gpu:
        gguf = find_qwen_gguf()
        if gguf:
            try:
                report["mode"] = "vllm"
                report["gguf"] = str(gguf)
                report["vllm"] = start_vllm(gpu, gguf)
                report["sandbox_record"] = write_sandbox(report)
                return report
            except Exception as exc:
                report["local_error"] = str(exc)[:400]
                print(f"Local vLLM did not start: {report['local_error']}")
                print("The pod can still sandbox a frontier model.")
        else:
            report["local_error"] = "Qwen3-32B-Q4_K_M.gguf is not on disk."
    report["mode"] = "frontier"
    frontier = prompt_frontier()
    report["frontier"] = {"base_url": frontier["base_url"], "model": frontier["model"]}
    report["sandbox_record"] = write_sandbox(report)
    return report


if __name__ == "__main__":
    print(json.dumps(boot(), indent=2))
