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
from u1_dev import chat_alias, enabled as dev_enabled, llama_ctx  # noqa: E402

FRONTIER = ROOT / ".u1-frontier.json"
PIDFILE = Path("/tmp/u1-vllm.pid")
LOG = Path("/tmp/u1-vllm.log")
LLAMA_PID = Path("/tmp/u1-llama.pid")
LLAMA_META = Path("/tmp/u1-llama.json")


def model_port():
    raw = os.environ.get("U1_VLLM_PORT", "").strip()
    if raw.isdigit():
        return int(raw)
    url = os.environ.get("U1_MODEL_URL", "").strip()
    if url:
        from urllib.parse import urlparse
        port = urlparse(url if "://" in url else "http://" + url).port
        if port:
            return port
    return 8081


VLLM_PORT = model_port()


def find_qwen_gguf():
    env = os.environ.get("U1_QWEN_GGUF", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    if dev_enabled():
        return find_dev_gguf()
    roots = [
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-32B-GGUF",
        Path("/run/media/ojoseph/git-repo/dev-data/huggingface/hub/models--Qwen--Qwen3-32B-GGUF"),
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


def find_dev_gguf():
    roots = [
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-GGUF",
        Path("/run/media/ojoseph/git-repo/dev-data/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-GGUF"),
        ROOT / "models",
        Path.home() / ".cache/llama.cpp",
    ]
    names = (
        "qwen2.5-7b-instruct-q4_k_m.gguf",
        "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    )
    for folder in roots:
        if not folder.exists():
            continue
        for name in names:
            matches = sorted(folder.rglob(name))
            for path in matches:
                if path.is_file() and path.stat().st_size > 100_000_000:
                    # Keep the split filename so llama.cpp can find the second shard.
                    return path if "-of-" in path.name else path.resolve()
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


def llama_bin():
    env = os.environ.get("LLAMA_SERVER", "").strip()
    candidates = [
        env,
        str(Path.home() / ".llama-app" / "llama"),
        "llama-server",
        "llama",
    ]
    for item in candidates:
        if not item:
            continue
        path = Path(item)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        found = subprocess.run(["bash", "-lc", f"command -v {item}"], capture_output=True, text=True)
        if found.returncode == 0 and found.stdout.strip():
            return found.stdout.strip()
    return None


def vllm_ready():
    try:
        with urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=1.5) as response:
            return response.status == 200
    except Exception:
        return False


def served_model_id():
    try:
        with urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=1.5) as response:
            data = json.loads(response.read().decode("utf-8", "replace") or "{}")
        items = data.get("data") or data.get("models") or []
        if items:
            return str(items[0].get("id") or items[0].get("name") or items[0].get("model") or "")
    except Exception:
        return ""
    return ""


def stop_local_model():
    for path in (PIDFILE, LLAMA_PID):
        if not path.is_file():
            continue
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
            os.kill(pid, 15)
            try:
                os.killpg(pid, 15)
            except Exception:
                pass
        except Exception:
            pass
        path.unlink(missing_ok=True)
    for _ in range(20):
        if not vllm_ready():
            return
        time.sleep(0.25)


def start_llama(gpu, gguf):
    binary = llama_bin()
    if not binary:
        raise RuntimeError("llama.cpp is not installed for the Qwen3-32B fallback.")
    if vllm_ready() and served_model_id() in {"", chat_alias()}:
        return {"started": False, "url": f"http://127.0.0.1:{VLLM_PORT}", "runtime": "llama.cpp"}
    if vllm_ready():
        stop_local_model()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    cmd = [
        binary, "serve",
        "--model", str(gguf),
        "--alias", chat_alias(),
        "--host", "127.0.0.1",
        "--port", str(VLLM_PORT),
        "--gpu-layers", "99",
        "--flash-attn", "on",
        "--ctx-size", llama_ctx(),
        "--jinja",
        "--sleep-idle-seconds", os.environ.get("U1_LLAMA_SLEEP_IDLE", "5"),
    ]
    LOG.write_text("", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=LOG.open("a"), stderr=subprocess.STDOUT, start_new_session=True)
    PIDFILE.write_text(str(proc.pid), encoding="utf-8")
    LLAMA_PID.write_text(str(proc.pid), encoding="utf-8")
    LLAMA_META.write_text(json.dumps({
        "pid": proc.pid,
        "cmd": cmd,
        "env": {"CUDA_VISIBLE_DEVICES": gpu["uuid"]},
    }, indent=2) + "\n", encoding="utf-8")
    for _ in range(180):
        if vllm_ready():
            return {"started": True, "url": f"http://127.0.0.1:{VLLM_PORT}", "pid": proc.pid, "runtime": "llama.cpp"}
        if proc.poll() is not None:
            raise RuntimeError(f"llama.cpp exited. See {LOG}")
        time.sleep(1)
    raise RuntimeError(f"llama.cpp did not become ready. See {LOG}")


def start_local_model(gpu, gguf):
    if dev_enabled():
        print("Developer mode: starting Qwen2.5-7B-Instruct instead of Qwen3-32B.")
        return start_llama(gpu, gguf)
    try:
        report = start_vllm(gpu, gguf)
        report["runtime"] = "vllm"
        return report
    except Exception as exc:
        print(f"vLLM did not start: {exc}")
        print("Trying llama.cpp with the same Qwen3-32B GGUF.")
        return start_llama(gpu, gguf)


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
        "--enable-sleep-mode",
    ]
    env["VLLM_SERVER_DEV_MODE"] = "1"
    LOG.write_text("", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=LOG.open("a"), stderr=subprocess.STDOUT, start_new_session=True)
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
        "served_model": chat_alias() if report.get("mode") == "vllm" else (report.get("frontier") or {}).get("model"),
        "dev": dev_enabled(),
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
                report["vllm"] = start_local_model(gpu, gguf)
                report["sandbox_record"] = write_sandbox(report)
                return report
            except Exception as exc:
                report["local_error"] = str(exc)[:400]
                print(f"Local vLLM did not start: {report['local_error']}")
                print("The pod can still sandbox a frontier model.")
        else:
            report["local_error"] = (
                "Qwen2.5-7B-Instruct GGUF is not on disk."
                if dev_enabled()
                else "Qwen3-32B-Q4_K_M.gguf is not on disk."
            )
    report["mode"] = "frontier"
    frontier = prompt_frontier()
    report["frontier"] = {"base_url": frontier["base_url"], "model": frontier["model"]}
    report["sandbox_record"] = write_sandbox(report)
    return report


if __name__ == "__main__":
    print(json.dumps(boot(), indent=2))
