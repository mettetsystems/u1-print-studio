"""Check for an RTX 5090, start vLLM with Qwen3-32B Q4_K_M, or prompt for a frontier API key.

Role: host-side model bootstrap for the disconnected pod. Invoked by pod/run.sh
(`make pod` / `make pod-dev`) before the Pod YAML is patched and played.
Prints a JSON boot report on stdout.

Local path: gpu_assign.find_5090 requires a card whose name contains 5090 and
at least 24000 MB. Then find_qwen_gguf locates Qwen3-32B-Q4_K_M.gguf, or in
developer mode (U1_DEV) find_dev_gguf locates Qwen2.5-7B-Instruct. start_local_model
tries vLLM from .vllm (running setup-vllm.sh if needed) and falls back to llama.cpp.
Developer mode skips vLLM and starts llama.cpp directly.

Frontier path: if there is no suitable 5090, no GGUF, or the local runtime fails,
prompt_frontier reads or writes .u1-frontier.json (mode 0600) or uses
U1_FRONTIER_API_KEY / U1_FRONTIER_URL / U1_FRONTIER_MODEL.

Always writes pod/sandbox.json without the API key. run.sh mounts that file and
rewrites U1_MODEL_URL from sandbox.json endpoint. stop.sh kills pid files
/tmp/u1-vllm.pid and /tmp/u1-llama.pid and matches llama/vLLM on port 8081.

Environment: U1_VLLM_PORT, U1_MODEL_URL, U1_QWEN_GGUF, U1_QWEN_TOKENIZER,
U1_VLLM_MAX_LEN, U1_LLAMA_SLEEP_IDLE, U1_DEV, U1_LLAMA_CTX, LLAMA_SERVER,
CUDA_VISIBLE_DEVICES (set per start to the 5090 UUID).
"""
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
    """Choose the loopback port for the local chat runtime.

    Inputs: U1_VLLM_PORT if it is all digits; otherwise the port parsed from
    U1_MODEL_URL (http:// is prepended when the scheme is missing).
    Output: integer port, default 8081.
    Side effects: none.
    """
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


# Resolved once at import so every helper talks to the same port.
VLLM_PORT = model_port()


def find_qwen_gguf():
    """Locate the chat GGUF used for local serving.

    Inputs: U1_QWEN_GGUF if that path is a file; otherwise developer mode
    delegates to find_dev_gguf(). Production search roots are the Hugging Face
    Qwen3-32B-GGUF caches, ROOT/models, and ~/.cache/llama.cpp.
    Output: resolved Path to Qwen3-32B-Q4_K_M.gguf larger than 1e9 bytes, or None.
    Side effects: filesystem reads only.
    """
    env = os.environ.get("U1_QWEN_GGUF", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    if dev_enabled():
        return find_dev_gguf()
    roots = [
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-32B-GGUF",
        Path("/run/media/ojoseph/model-repo/huggingface/hub/models--Qwen--Qwen3-32B-GGUF"),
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
    """Locate a Qwen2.5-7B-Instruct Q4_K_M GGUF for developer mode.

    Inputs: none. Search roots match find_qwen_gguf but under the 7B cache names.
    Accepted filenames include a split first shard.
    Output: Path larger than 1e8 bytes, or None. Split shards keep the original
    path (not resolve()) so llama.cpp can open the sibling shard beside it.
    Side effects: filesystem reads only.
    """
    roots = [
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-GGUF",
        Path("/run/media/ojoseph/model-repo/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-GGUF"),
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
    """Choose a tokenizer path or Hub id for vLLM --tokenizer / --hf-config-path.

    Inputs: U1_QWEN_TOKENIZER if that path exists; else ROOT/models/Qwen3-32B
    when tokenizer.json or tokenizer_config.json is present; else the first
    Hugging Face snapshot of Qwen/Qwen3-32B that has tokenizer_config.json.
    Output: filesystem path string, or the Hub id "Qwen/Qwen3-32B".
    Side effects: filesystem reads only. Does not download.
    """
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
    """Return the venv vLLM console script if it exists.

    Inputs: none. Looks only at ROOT/.vllm/bin/vllm, not PATH.
    Output: path string or None.
    Side effects: none.
    """
    local = ROOT / ".vllm/bin/vllm"
    if local.is_file():
        return str(local)
    return None


def llama_bin():
    """Find a llama.cpp server binary.

    Inputs: LLAMA_SERVER, then ~/.llama-app/llama, then llama-server, then llama.
    A candidate that is an executable file is returned as-is. Otherwise
    `bash -lc command -v` is used so login PATH is visible.
    Output: path or command string, or None.
    Side effects: may spawn bash.
    """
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
    """Probe whether something on VLLM_PORT answers GET /v1/models with HTTP 200.

    Inputs: none. Uses the module-level VLLM_PORT.
    Output: True on success, False on any error or timeout (1.5 s).
    Side effects: one loopback HTTP request. The name is historical; llama.cpp
    is probed the same way.
    """
    try:
        with urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=1.5) as response:
            return response.status == 200
    except Exception:
        return False


def served_model_id():
    """Read the first model id from GET /v1/models on VLLM_PORT.

    Inputs: none.
    Output: id, name, or model field of the first entry, or "" on failure.
    Side effects: one loopback HTTP request.
    """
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
    """SIGTERM the processes recorded in the vLLM and llama pid files.

    Inputs: none. Reads PIDFILE and LLAMA_PID.
    Output: none.
    Side effects: kill and killpg with signal 15, unlink the pid files, then
    poll vllm_ready() up to 20 times at 0.25 s. Errors are swallowed.
    """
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
    """Start llama.cpp as an OpenAI-compatible server on VLLM_PORT.

    Inputs: gpu dict with uuid (from find_5090); gguf Path to the model file.
    Output: dict with started, url, runtime "llama.cpp", and pid when newly started.
    Side effects: may call stop_local_model(); sets CUDA_VISIBLE_DEVICES to the
    5090 UUID; truncates LOG; Popen with start_new_session; writes PIDFILE,
    LLAMA_PID, and LLAMA_META; waits up to 180 s for /v1/models.
    Flags: --alias from u1_dev.chat_alias(), --gpu-layers 99, --flash-attn on,
    --ctx-size from llama_ctx(), --jinja, --sleep-idle-seconds from
    U1_LLAMA_SLEEP_IDLE (default 5). The command always inserts the `serve`
    subcommand after the binary name.
    If a server is already ready and its model id is empty or equals chat_alias(),
    returns without starting. A different ready model is stopped first.
    """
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
    """Start the local chat runtime for the detected 5090.

    Inputs: gpu dict, gguf Path.
    Output: start_llama or start_vllm report, with runtime set.
    Side effects: developer mode prints and calls start_llama only. Production
    tries start_vllm; on any exception prints the error and falls back to
    start_llama with the same GGUF.
    """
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
    """Start vLLM serving the Qwen3-32B GGUF on VLLM_PORT.

    Inputs: gpu dict with uuid; gguf Path.
    Output: dict with started False if already ready, otherwise started True,
    url, and pid.
    Side effects: if .vllm/bin/vllm is missing, runs bash setup-vllm.sh (network
    install). Pins CUDA_VISIBLE_DEVICES. Sets VLLM_SERVER_DEV_MODE=1 so sleep
    mode endpoints exist. Truncates LOG, Popen start_new_session, writes PIDFILE,
    waits up to 180 s.
    Flags: --tokenizer and --hf-config-path from find_tokenizer(),
    --served-model-name Qwen3-32B-Q4_K_M, --max-model-len from U1_VLLM_MAX_LEN
    (default 8192), --enable-sleep-mode so gpu_coord.py can sleep Qwen in RAM.
    """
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
    """Persist frontier credentials for later pod starts.

    Inputs: api_key, base_url (trailing slash stripped), model name.
    Output: the payload dict that was written.
    Side effects: writes ROOT/.u1-frontier.json and chmod 0600. Git ignores
    that file. run.sh mounts it into the studio container.
    """
    payload = {
        "base_url": base_url.rstrip("/"),
        "model": model,
        "api_key": api_key,
    }
    FRONTIER.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(FRONTIER, 0o600)
    return payload


def load_frontier():
    """Load saved or environment frontier settings without prompting.

    Inputs: .u1-frontier.json if present; else U1_FRONTIER_API_KEY plus optional
    U1_FRONTIER_URL (default https://api.openai.com) and U1_FRONTIER_MODEL
    (default gpt-4.1).
    Output: dict with base_url, model, api_key, or None.
    Side effects: may read the JSON file.
    """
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
    """Return frontier settings, prompting on a TTY when nothing is stored.

    Inputs: load_frontier(); stdin TTY; U1_FRONTIER_* environment variables.
    Output: dict with base_url, model, api_key.
    Side effects: may print, read a hidden key via getpass, read URL and model
    from stdin, and call save_frontier. Raises RuntimeError when no key can be
    obtained.
    """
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
    """Write the non-secret sandbox record consumed by run.sh and the studio.

    Inputs: boot report with mode, optional vllm.url, optional frontier.base_url
    and frontier.model.
    Output: the safe dict that was written.
    Side effects: writes pod/sandbox.json. mode vllm is recorded even when the
    runtime was llama.cpp, because boot() sets mode to "vllm" for any local start.
    served_model is chat_alias() in local mode. The API key is omitted.
    """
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
    """Choose a local 5090 runtime or a frontier endpoint and record the sandbox.

    Inputs: list_gpus / find_5090; find_qwen_gguf; start_local_model; prompt_frontier.
    Output: report dict with gpus, gpu_5090, mode, sandbox, and either vllm or
    frontier plus sandbox_record. local_error is set when the local path fails.
    Side effects: may start vLLM or llama.cpp, may prompt and write
    .u1-frontier.json, always writes pod/sandbox.json on success paths that
    return. Prints local failure messages.
    """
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
