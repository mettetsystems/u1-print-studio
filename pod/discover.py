"""Find OpenAI-compatible model servers that stay on this machine."""
import argparse
import ipaddress
import json
import os
import socket
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(__file__).resolve().parent / "runtime.json"

DEFAULT_PORTS = (
    ("env", None),
    ("ollama", 11434),
    ("lm-studio", 1234),
    ("llama.cpp", 8080),
    ("llama.cpp", 8081),
    ("vllm", 8000),
    ("localai", 8080),
    ("kobold", 5001),
    ("text-generation-webui", 5000),
    ("jan", 1337),
)

HOSTS = (
    "127.0.0.1",
    "localhost",
    "host.containers.internal",
    "host.docker.internal",
    "host.k3s.internal",
)


def local_host(host):
    if not host:
        return False
    name = host.strip("[]").lower()
    if name in {"localhost", "host.containers.internal", "host.docker.internal", "host.k3s.internal"}:
        return True
    try:
        addr = ipaddress.ip_address(name)
    except ValueError:
        try:
            infos = socket.getaddrinfo(name, None)
        except socket.gaierror:
            return False
        return all(local_host(item[4][0]) for item in infos)
    return bool(addr.is_loopback or addr.is_private or addr.is_link_local)


def normalize_base(url):
    parsed = urlparse(url if "://" in url else "http://" + url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Model endpoints must be HTTP on this machine")
    if not local_host(parsed.hostname):
        raise ValueError("Refusing a model endpoint that is not local")
    base = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port:
        base += f":{parsed.port}"
    return base.rstrip("/")


def fetch_json(url, timeout=0.6):
    req = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", "replace") or "{}")
    except HTTPError as exc:
        exc.close()
        raise


def models_from(base):
    names = []
    for path in ("/v1/models", "/models", "/api/tags"):
        try:
            data = fetch_json(base + path)
        except (URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            names += [item.get("id") or item.get("name") for item in data["data"] if isinstance(item, dict)]
        elif isinstance(data, dict) and isinstance(data.get("models"), list):
            names += [item.get("name") or item.get("model") for item in data["models"] if isinstance(item, dict)]
        if names:
            break
    return [name for name in names if name]


def probe(base, label):
    try:
        models = models_from(base)
        fetch_json(base + "/v1/models")
        reachable = True
    except (URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError):
        models = models_from(base)
        reachable = bool(models)
        if not reachable:
            try:
                fetch_json(base + "/health")
                reachable = True
            except (URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError):
                reachable = False
    if not reachable:
        return None
    return {
        "label": label,
        "base_url": base,
        "chat_url": base + "/v1/chat/completions",
        "models": models,
        "model": os.environ.get("U1_MODEL") or (models[0] if models else "local"),
    }


def candidate_bases():
    seen = []
    env = os.environ.get("U1_MODEL_URL", "").strip()
    if env:
        seen.append(("env", normalize_base(env)))
    extra_hosts = [h.strip() for h in os.environ.get("U1_MODEL_HOSTS", "").split(",") if h.strip()]
    hosts = list(HOSTS) + extra_hosts
    extra_ports = [int(p) for p in os.environ.get("U1_MODEL_PORTS", "").split(",") if p.strip().isdigit()]
    ports = [port for _, port in DEFAULT_PORTS if port] + extra_ports
    for host in hosts:
        if not local_host(host):
            continue
        for port in ports:
            label = next((name for name, value in DEFAULT_PORTS if value == port), f"port-{port}")
            item = (label, f"http://{host}:{port}")
            if item not in seen:
                seen.append(item)
    return seen


def find_gguf(limit=12):
    roots = [
        ROOT / "models",
        Path(os.environ.get("U1_MODELS_DIR", "")),
        Path.home() / ".cache/llama.cpp",
        Path.home() / "models",
    ]
    found = []
    for folder in roots:
        if not folder or not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*.gguf")):
            if path.name.endswith(".downloadInProgress") or path.stat().st_size < 1_000_000:
                continue
            found.append({"path": str(path), "bytes": path.stat().st_size})
            if len(found) >= limit:
                return found
    return found


def frontier_endpoint():
    path = ROOT / ".u1-frontier.json"
    data = None
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
    elif os.environ.get("U1_FRONTIER_API_KEY"):
        data = {
            "base_url": os.environ.get("U1_FRONTIER_URL", "https://api.openai.com"),
            "model": os.environ.get("U1_FRONTIER_MODEL", "gpt-4.1"),
            "api_key": os.environ.get("U1_FRONTIER_API_KEY"),
        }
    if not data or not data.get("api_key") or not data.get("base_url"):
        return None
    base = data["base_url"].rstrip("/")
    if base.endswith("/v1"):
        chat = base + "/chat/completions"
        models = base + "/models"
    else:
        chat = base + "/v1/chat/completions"
        models = base + "/v1/models"
    return {
        "label": "frontier",
        "base_url": base,
        "chat_url": chat,
        "models_url": models,
        "models": [data.get("model") or "frontier"],
        "model": data.get("model") or "frontier",
        "api_key": data["api_key"],
        "remote": True,
    }


def discover():
    endpoints = []
    for label, base in candidate_bases():
        hit = probe(base, label)
        key = (hit or {}).get("base_url", "").replace("://localhost", "://127.0.0.1")
        if hit and key not in {item["base_url"].replace("://localhost", "://127.0.0.1") for item in endpoints}:
            endpoints.append(hit)
    chosen = endpoints[0] if endpoints else None
    frontier = None if chosen else frontier_endpoint()
    if frontier:
        chosen = {k: v for k, v in frontier.items() if k != "api_key"}
        chosen["has_api_key"] = True
    return {
        "offline": frontier is None,
        "endpoints": endpoints,
        "selected": chosen,
        "gguf": find_gguf(),
        "llama_server": bool(os.environ.get("LLAMA_SERVER") or _which("llama-server")),
        "frontier": bool(frontier),
    }


def _which(name):
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(folder) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def save(report, path=RUNTIME):
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def load(path=RUNTIME):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return discover()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = discover()
    if args.save:
        save(report)
    print(json.dumps(report, indent=2))
    if args.check and not report["endpoints"] and not report["gguf"]:
        raise SystemExit("No local model endpoint or GGUF file found")


if __name__ == "__main__":
    main()
