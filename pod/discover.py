"""Find OpenAI-compatible model servers that stay on this machine."""
# Role: probe loopback and container-host aliases for local chat servers, list
# nearby GGUF files, and optionally record a frontier endpoint without putting
# the API key in the saved selected object.
# Invoked as `python3 pod/discover.py --save` by `make discover`, by
# pod/install.sh, and by pod/entrypoint.sh inside the studio container.
# pod/test_pod.py imports local_host, normalize_base, probe, and discover.
# pod/agent.py calls discover() when choosing a chat endpoint.
# Saved report path: pod/runtime.json. install.sh later adds image, gguf_sidecar,
# and orca_host to that file.
# The module docstring above is CLI help via argparse description=__doc__;
# leave it unchanged.
#
# Environment: U1_MODEL_URL is probed first. U1_MODEL_HOSTS and U1_MODEL_PORTS
# add extra candidates. U1_MODEL overrides the chosen model name. U1_MODELS_DIR
# adds a GGUF search root. LLAMA_SERVER or llama-server on PATH sets
# llama_server in the report. Frontier fallback uses .u1-frontier.json or
# U1_FRONTIER_API_KEY / U1_FRONTIER_URL / U1_FRONTIER_MODEL, and only when no
# local endpoint answered.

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

# ("env", None) is a placeholder; candidate_bases inserts U1_MODEL_URL separately.
# Ports match common local runtimes. 8080 is listed for both llama.cpp and
# LocalAI; the first matching label wins when naming a hit. 8081 is the port
# model_boot.py uses for host vLLM / llama.cpp.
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

# host.containers.internal / host.docker.internal / host.k3s.internal let a
# process inside the pod reach services on the host. hostNetwork in the Pod
# YAML also makes 127.0.0.1 the host loopback.
HOSTS = (
    "127.0.0.1",
    "localhost",
    "host.containers.internal",
    "host.docker.internal",
    "host.k3s.internal",
)


def local_host(host):
    """Return True when host is loopback, private, link-local, or a known alias.

    Inputs: hostname or IP string, possibly with brackets.
    Output: bool. Unresolvable names are False. A DNS name is local only when
    every resolved address is local.
    Side effects: may call getaddrinfo.
    """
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
    """Turn a user URL into scheme://host[:port] and reject non-local targets.

    Inputs: URL string, with or without a scheme (http:// is assumed).
    Output: base URL without a trailing slash. Path, query, and credentials
    are dropped.
    Side effects: none. Raises ValueError for non-HTTP schemes or non-local hosts.
    Frontier URLs such as https://api.openai.com fail this check; they are
    handled separately by frontier_endpoint().
    """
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
    """GET url and parse a JSON object.

    Inputs: absolute URL, timeout seconds (default 0.6 so a full scan stays short).
    Output: decoded JSON, or {} for an empty body.
    Side effects: one HTTP request. HTTPError is closed then re-raised.
    """
    req = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", "replace") or "{}")
    except HTTPError as exc:
        exc.close()
        raise


def models_from(base):
    """Collect model names from OpenAI, generic, or Ollama list endpoints.

    Inputs: base URL without a trailing path.
    Output: list of non-empty name strings. Tries /v1/models, /models, /api/tags
    and stops at the first path that yields names. Failures on a path are skipped.
    Side effects: up to three HTTP requests.
    """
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
    """Decide whether base is a usable local model server.

    Inputs: base URL, label string stored on the hit.
    Output: dict with label, base_url, chat_url, models, and model, or None.
    model is U1_MODEL if set, else the first listed name, else "local".
    Side effects: HTTP requests. Success requires models_from plus a second
    GET /v1/models. If that pair fails, models_from is tried again; if still
    empty, GET /health can mark the server reachable with an empty model list.
    """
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
    """Build the ordered list of (label, base_url) pairs to probe.

    Inputs: U1_MODEL_URL (normalized, label "env"), HOSTS plus U1_MODEL_HOSTS,
    DEFAULT_PORTS plus U1_MODEL_PORTS.
    Output: list of unique (label, url) tuples. Non-local extra hosts are skipped.
    Side effects: normalize_base may raise if U1_MODEL_URL is not local.
    """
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
    """Find local GGUF files that could be mounted as a sidecar or served.

    Inputs: optional limit (default 12). Roots: ROOT/models, U1_MODELS_DIR,
    ~/.cache/llama.cpp, ~/models.
    Output: list of {path, bytes}. Skips *.downloadInProgress and files under
    1e6 bytes. Stops when limit is reached.
    Side effects: recursive directory walks.
    """
    roots = [
        ROOT / "models",
        Path(os.environ["U1_MODELS_DIR"]) if os.getenv("U1_MODELS_DIR") else None,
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
    """Build a frontier endpoint record when credentials exist.

    Inputs: ROOT/.u1-frontier.json, or U1_FRONTIER_API_KEY with optional URL
    and model defaults.
    Output: dict including api_key and remote True, or None. chat_url and
    models_url account for a base that already ends with /v1.
    Side effects: may read the JSON file. Does not call the remote API.
    """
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
    """Probe candidates and assemble the runtime report.

    Inputs: candidate_bases, probe, find_gguf, frontier_endpoint.
    Output: dict with offline, endpoints, selected, gguf, llama_server, frontier.
    The first successful local probe wins. localhost and 127.0.0.1 are treated
    as the same host when de-duplicating. Frontier is considered only when no
    local endpoint answered; the selected copy drops api_key and sets
    has_api_key True. offline is True when frontier was not selected.
    Side effects: many short HTTP probes and filesystem walks.
    """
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
    """Find an executable on PATH without spawning a shell.

    Inputs: file name such as llama-server.
    Output: absolute path string, or None.
    Side effects: filesystem stats.
    """
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(folder) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def save(report, path=RUNTIME):
    """Write the discovery report as indented JSON.

    Inputs: report dict, optional path (default pod/runtime.json).
    Output: the path written.
    Side effects: overwrites the file.
    """
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def load(path=RUNTIME):
    """Read a saved report, or run discover() if the file is missing.

    Inputs: optional path.
    Output: report dict.
    Side effects: may probe the network via discover().
    """
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return discover()


def main():
    """CLI: always discover, optionally save, optionally fail if nothing local exists.

    --save writes pod/runtime.json. --check exits non-zero when both endpoints
    and gguf lists are empty. Always prints the report JSON.
    """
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
