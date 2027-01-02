"""Tool-calling loop against a local OpenAI-compatible model and in-pod MCP servers.

graph.run_code_3d calls chat() for Agentic CAD turns. app.py uses
list_mcp_tools() and skill_text() for status pages, and complete_json()
when the Joints tab sends written guidance. MCP servers are listed in
pod/mcp.json and started over stdio for each inventory or tool call.

The loop prefers native OpenAI tool_calls. If the endpoint rejects tools,
it retries with a smaller tool set (developer mode) and then with a JSON
fallback protocol. Memory tools (memory_read/write/search/forget) are
handled in-process against memory.py; other tools go through call_mcp.

GPU occupancy for Qwen is taken through gpu_coord.remote_occupy so Flux
or PartCrafter can sleep the chat model. complete_text writes Flux briefs
for graph.run_pipeline_stage via draft_brief().
"""
import asyncio
from contextlib import nullcontext
import json
import os
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from discover import discover
from memory import extract_facts, open_store, record_facts, record_tool

ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()
SKILL = ROOT / ".agents/skills/u1-design-local/SKILL.md"
HUMANOID = ROOT / ".agents/skills/u1-design/humanoid.md"
MCP = Path(__file__).resolve().parent / "mcp.json"
# Hard cap on model/tool round-trips in one chat() call.
MAX_TURNS = 10


# ---------------------------------------------------------------------------
# Routing, skill text and MCP server list
# ---------------------------------------------------------------------------

def pipeline_route():
    """Ask the pipeline service which modeling path it recommends.

    GET http://127.0.0.1:47833/status, returning data["route"] or the whole
    body. If the service is down, fall back to gpu_assign.route() on the
    host. If that also fails, return code-3d with the error as the reason.
    graph.current_route and image_review_ready consume this dict.
    """
    from urllib.request import urlopen
    try:
        # pipeline_route asks the pipeline service first. Timeout is 3 seconds.
        # The return is data["route"] when present, otherwise the whole body.
        with urlopen("http://127.0.0.1:47833/status", timeout=3) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
            return data.get("route") or data
    except Exception:
        try:
            sys.path.insert(0, str(ROOT))
            from gpu_assign import route
            return route()
        except Exception as exc:
            return {"path": "code-3d", "reason": str(exc)[:300]}


def skill_text():
    """Load the local design skill, appending the humanoid guide when present.

    app.skill serves this as JSON. build_system passes it to prompts.chat_system.
    """
    text = SKILL.read_text(encoding="utf-8")
    if HUMANOID.is_file():
        text += "\n\n# Bundled figure workflow\n\n" + HUMANOID.read_text(encoding="utf-8")
    return text


def load_servers():
    """Parse mcp.json into {name, command} rows with python and relative scripts resolved.

    The token "python" is replaced with U1_PYTHON or sys.executable. Relative
    script paths are resolved against ROOT so the pod can start servers from
    any cwd.
    """
    # load_servers replaces the token python with U1_PYTHON or sys.executable
    # and resolves relative script paths against ROOT.
    data = json.loads(MCP.read_text(encoding="utf-8"))
    servers = []
    python = os.environ.get("U1_PYTHON", sys.executable)
    for item in data["servers"]:
        if os.getenv("U1_CAD_ONLY") == "1":
            if item["name"] == "u1-photo":
                continue
            if item["name"] in ("blender", "freecad"):
                command = os.getenv("U1_" + item["name"].upper() + "_MCP")
                if command:
                    import shlex
                    servers.append({"name": item["name"], "command": shlex.split(command)})
                    continue
        command = [python if part == "python" else part for part in item["command"]]
        script = command[1]
        if not Path(script).is_absolute():
            command[1] = str((ROOT / script).resolve())
        servers.append({"name": item["name"], "command": command})
    return servers


def mcp_environment():
    """Keep host API credentials out of local tools and their child processes."""
    if os.getenv("U1_CAD_ONLY") == "1":
        keys = ("HOME", "PATH", "USER", "LANG", "DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR",
                "WAYLAND_DISPLAY", "ORCA_BIN", "U1_CAD_TIMEOUT", "U1_CAD_ONLY", "TMPDIR")
        env = {key: os.environ[key] for key in keys if key in os.environ}
    else:
        env = dict(os.environ)
    return dict(env, U1_ROOT=str(ROOT), U1_OFFLINE="1")


class Snapshot:
    """Coalesce concurrent refreshes and expire successful results on a monotonic clock."""
    def __init__(self, ttl):
        self.ttl = ttl
        self.until = 0
        self.checked = None
        self.lock = asyncio.Lock()

    async def get(self, fetch):
        async with self.lock:
            loop = asyncio.get_running_loop()
            if loop.time() >= self.until:
                self.value = await fetch()
                self.checked = time.time()
                self.until = loop.time() + self.ttl
            return self.value


_inventory = Snapshot(300)


def mcp_checked():
    return _inventory.checked


async def list_mcp_tools(force=False):
    if force:
        _inventory.until = 0
    return await _inventory.get(_probe_servers)


async def _probe_servers():
    """Start each MCP server, list its tools, and shut it down.

    Returns a list of {"name", "ok", "tools", optional "error"}. Each tool
    name is qualified as "server__tool" so the model can address it. A
    server that fails to start is recorded with ok=False and an empty tool
    list rather than aborting the inventory. app.status and chat() call this.
    """
    # list_mcp_tools starts each server, lists tools, and shuts it down.
    # A server that fails to start is recorded with ok=False rather than aborting.
    async def probe(server):
        params = StdioServerParameters(command=server["command"][0], args=server["command"][1:],
                                       env=mcp_environment())
        try:
            async with asyncio.timeout(15), stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as client:
                    await client.initialize()
                    tools = []
                    for tool in (await client.list_tools()).tools:
                        tools.append({
                            "name": f"{server['name']}__{tool.name}",
                            "server": server["name"],
                            "tool": tool.name,
                            "description": tool.description or tool.name,
                            "schema": tool.inputSchema or {"type": "object", "properties": {}},
                        })
                    row = {"name": server["name"], "ok": True, "tools": tools}
                    # Only run the known, read-only status calls of bundled adapters.
                    name = server["name"]
                    if name in ("blender", "freecad", "orca") and not os.getenv(f"U1_{name.upper()}_MCP"):
                        result = await client.call_tool(name + "_status", {})
                        if result.isError:
                            row["error"] = "Application probe failed"
                        else:
                            info = result.structuredContent or json.loads(result.content[0].text)
                            row["available"] = bool(info.get("available"))
                            row["runtime"] = info.get("runtime") or Path(info.get("binary") or "").name
                    return row
        except Exception as exc:
            return {"name": server["name"], "ok": False, "error": str(exc)[:400] or type(exc).__name__, "tools": []}

    # Bound cold-start memory while allowing two independent probes at a time.
    limit = asyncio.Semaphore(2)

    async def limited(server):
        async with limit:
            return await probe(server)

    return await asyncio.gather(*(limited(server) for server in load_servers()))


async def call_mcp(qualified, arguments, job_id=None):
    """Run one MCP tool in a fresh stdio session and return a JSON-like result.

    qualified is "server__tool". job_id is passed as U1_JOB_ID so workspace
    tools can write into the current project. Prefers structuredContent,
    then JSON-parsed text, then {"text": ...}, then {"ok": True}.
    Tool errors raise RuntimeError after the client context exits so the
    MCP error text is not lost to a cleanup exception.
    """
    server_name, tool_name = qualified.split("__", 1)
    server = next(item for item in load_servers() if item["name"] == server_name)
    # Tool sessions also force U1_ROOT and U1_OFFLINE.
    env = mcp_environment()
    # Workspace tools use U1_JOB_ID to rewrite outputs/ into the project folder.
    if job_id:
        env["U1_JOB_ID"] = str(job_id)
    params = StdioServerParameters(command=server["command"][0], args=server["command"][1:],
                                   env=env)
    async with asyncio.timeout(int(os.getenv("U1_CAD_TIMEOUT", "300")) + 15), stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            result = await client.call_tool(tool_name, arguments or {})
    # Raise outside the client context so the tool's own message survives.
    # Raise outside the client context so the tool's own message survives cleanup.
    if result.isError:
        raise RuntimeError(" ".join(getattr(c, "text", str(c)) for c in result.content)[:2000])
    if result.structuredContent:
        return result.structuredContent
    if result.content:
        text = getattr(result.content[0], "text", str(result.content[0]))
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}
    return {"ok": True}


# ---------------------------------------------------------------------------
# OpenAI tool schema mapping
# ---------------------------------------------------------------------------

def openai_name(name):
    """OpenAI function names cannot contain hyphens; MCP server names can."""
    return name.replace("-", "_")


def openai_tools(inventory):
    """Convert the MCP inventory into OpenAI chat-completions tool objects."""
    # openai_tools converts the MCP inventory into chat-completions tool objects.
    # The description is prefixed with the server name.
    tools = []
    for server in inventory:
        for tool in server["tools"]:
            tools.append({
                "type": "function",
                "function": {
                    "name": openai_name(tool["name"]),
                    "description": f"{tool['server']}: {tool['description']}",
                    "parameters": tool["schema"],
                },
            })
    return tools


def original_tool_name(inventory, name):
    """Map an OpenAI function name back to the qualified MCP or memory tool.

    Hyphen-to-underscore is reversed via the inventory. Memory tools are
    registered under memory_read etc. and mapped to memory__read.
    Unknown names are returned unchanged.
    """
    # original_tool_name reverses hyphen-to-underscore via the inventory.
    # Memory tools map memory_read to memory__read, and likewise for the others.
    lookup = {openai_name(tool["name"]): tool["name"] for server in inventory for tool in server["tools"]}
    lookup.update({
        "memory_read": "memory__read",
        "memory_write": "memory__write",
        "memory_search": "memory__search",
        "memory_forget": "memory__forget",
    })
    return lookup.get(name, name)


# In-process tools advertised alongside MCP tools when not in compact mode.
MEMORY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "memory_read",
            "description": "Read the current job memory summary.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Search the current job memory for a dimension, file, joint or decision.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_write",
            "description": "Write one exact fact to the current job memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "exact": {"type": "boolean"},
                },
                "required": ["kind", "key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_forget",
            "description": "Forget a replaced fact in the current job memory.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}, "id": {"type": "integer"}},
            },
        },
    },
]


def call_memory(store, job_id, name, arguments):
    """Dispatch memory__read/search/write/forget against the current job store.

    Returns a dict the model can read as a tool result. Unknown names raise
    ValueError. write uses exact=True unless the model passes exact.
    """
    # call_memory dispatches memory__read/search/write/forget. Unknown names raise.
    # write uses exact=True unless the model passes exact.
    arguments = arguments or {}
    if name == "memory__read":
        return {"job_id": job_id, "summary": store.summary(job_id), "records": store.read(job_id)}
    # search uses the query argument, defaulting to empty.
    if name == "memory__search":
        return {"job_id": job_id, "records": store.search(job_id, arguments.get("query", ""))}
    if name == "memory__write":
        memory_id = store.write(
            job_id,
            arguments.get("kind", "note"),
            arguments.get("key", "note"),
            arguments.get("value", ""),
            exact=arguments.get("exact", True),
        )
        return {"job_id": job_id, "id": memory_id}
    if name == "memory__forget":
        count = store.forget(job_id, key=arguments.get("key"), memory_id=arguments.get("id"))
        return {"job_id": job_id, "forgotten": count}
    raise ValueError("Unknown memory tool")


# ---------------------------------------------------------------------------
# GPU occupancy and one-shot model completions
# ---------------------------------------------------------------------------

def gpu_session(endpoint, role="qwen"):
    """Context manager that asks the GPU coordinator to occupy `role`.

    Default role is qwen for chat. remote_occupy lives in the repo-root
    gpu_coord module, so ROOT is added to sys.path first.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if endpoint.get("remote") or endpoint.get("label") == "frontier":
        return nullcontext()
    # gpu_session asks the GPU coordinator to occupy role, default qwen for chat.
    # ROOT is added to sys.path because gpu_coord lives at the repository root.
    from gpu_coord import remote_occupy
    return remote_occupy(role)


def tuning():
    """The shared generation settings module (gen_settings.py at the project root)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import gen_settings
    return gen_settings


def sampling(endpoint, purpose="chat"):
    """Temperature, top_p and friends chosen in the Settings panel."""
    remote = bool(endpoint.get("remote") or endpoint.get("label") == "frontier")
    return tuning().llm_params(purpose, remote)


def complete_text(prompt, endpoint=None):
    """Run a one-shot Qwen completion and return the Flux brief text.

    Discovers an endpoint if none is given. Holds the qwen GPU session for
    the duration of _complete_text. Raises RuntimeError if no endpoint exists.
    """
    import re
    endpoint = endpoint or discover().get("selected")
    if not endpoint:
        raise RuntimeError("No local model endpoint is reachable.")
    with gpu_session(endpoint):
        return _complete_text(prompt, endpoint)


def _complete_text(prompt, endpoint):
    """POST a brief-writing chat completion and strip think tags.

    Temperature 0.3. Empty content after stripping raises RuntimeError.
    Caller must already hold the GPU session.
    """
    import re
    data = post_chat(endpoint, {
        "model": endpoint.get("model") or "local",
        "messages": [
            {"role": "system", "content": "Write only the reconstruction-ready Flux subject brief. No preamble."},
            {"role": "user", "content": prompt},
        ],
        **sampling(endpoint, "brief"),
    })
    text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise RuntimeError("The local model returned an empty image brief")
    return text


def complete_json(prompt, endpoint=None):
    """Ask the model for a JSON object, used by joint_plan.guide.

    Requests response_format json_object at temperature 0.1. Returns the
    stripped content with think tags removed; the caller parses JSON.
    """
    import re
    endpoint = endpoint or discover().get("selected")
    if not endpoint:
        raise RuntimeError("No local model endpoint is reachable.")
    with gpu_session(endpoint):
        data = post_chat(endpoint, {
            "model": endpoint.get("model") or "local",
            "messages": [
                {"role": "system", "content": "You edit articulation plans for 3D printed figures. Reply with JSON only."},
                {"role": "user", "content": prompt},
            ],
            **sampling(endpoint, "json"),
            "response_format": {"type": "json_object"},
        })
    text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def draft_brief(user_text, feedback="", previous="", packet=""):
    """Build or revise a Flux subject brief from the request and artifacts.

    With feedback, asks the model to revise the previous brief. Without it,
    asks for an initial best-guess brief. packet is the artifacts.context_packet
    text. If the model call fails, falls back to previous-or-request text,
    appending the feedback when present. graph.run_pipeline_stage calls this.
    """
    request = " ".join(str(user_text or "").split())
    artifact_note = f"\nCurrent job artifacts:\n{packet}" if packet else ""
    if feedback:
        ask = (
            "Revise this reconstruction-ready Flux brief from the draft artifacts and user feedback.\n"
            f"Original request: {request}\n"
            f"Previous brief: {previous or request}\n"
            f"User feedback: {feedback}\n"
            "Revise the selected draft image. Keep one isolated printable object, the same viewpoint and silhouette unless the user asks to change them, full object in frame, plain neutral background, soft even lighting."
            + artifact_note
        )
    else:
        ask = (
            "Make an initial best-guess reconstruction-ready Flux brief for this design request.\n"
            f"Request: {request}\n"
            "Keep one centered isolated printable object, three-quarter view, full object in frame, plain neutral background, soft even lighting, thick features, stable base, no hard shadows or rim light."
            + artifact_note
        )
    try:
        return complete_text(ask)
    except Exception:
        base = previous or request
        if feedback:
            return f"{base}. Apply this revision: {feedback}"
        return base


def latest_user_text(messages):
    """Return the last user message content, or "" if none."""
    for item in reversed(messages):
        if item.get("role") == "user":
            return str(item.get("content") or "")
    return ""


# Tools kept when sandbox.json has "dev": true, to fit a smaller context window.
COMPACT_TOOLS = {"detailed_draft", "fit_character", "inspect_stl", "adjust_stl", "boolean_stl", "add_joint", "locate_on_object", "joint_draft",
                 "list_joints", "write_file", "run_cadquery", "read_file", "import_stl", "export_stl"}


def small_context():
    """True when pod/sandbox.json marks developer mode ("dev": true).

    Missing or invalid JSON is treated as full-context mode.
    """
    try:
        return bool(json.loads((ROOT / "pod" / "sandbox.json").read_text(encoding="utf-8")).get("dev"))
    except (OSError, ValueError):
        return False


def compact_system(job_id, query):
    """Short instructions that fit the developer model's context window.

    Includes orientation text, joint ids, the current joint plan, the last
    8 part paths, and the tail of viewer markup. query is accepted for
    signature parity with build_system and is unused. Does not include the
    full skill markdown or MCP inventory.
    """
    sys.path.insert(0, str(ROOT))
    from joint_catalog import JOINT_BY_ID, ORIENTATION_TEXT
    from joint_plan import context
    from artifacts import load_state, project_parts
    from markup import job_summary
    state = load_state(job_id)
    parts = project_parts(job_id)[-8:]
    return "\n".join(filter(None, [
        "You are the local U1 Agentic CAD assistant for printable 3D models. Units are millimeters. Never submit a print.",
        "Call the provided tools to inspect and change STL files. Keep originals and write new files under "
        + (state.get("output_dir") or "outputs") + "/. Report the files you wrote. Be brief.",
        "Orientation: " + ORIENTATION_TEXT,
        "Use locate_on_object to turn those words into coordinates and add_joint to attach a joint. "
        "add_joint names its own output file. Never move an object with adjust_stl to imitate a joint. "
        "Pinned joints in the draft are exact spots the user chose. Apply all pinned notes in one pass. "
        "For 100 mm humanoids or subframe joint drafts use detailed_draft. For 150–240 mm snap-on kits use fit_character on the selected upright STL. Report warnings. "
        "For conventional drafts only, mirrored pairs share one joint entry; split a part only on request with joint_draft guide 'split <part>'. "
        "Use joint_draft to create, guide or build the project's joint plan. "
        "Check finished wall samples, combined poses, gravity and peak moments. Keep unknown capacity explicit. "
        "Inspect plate warnings and G-code, and require Orca preview before printing. "
        "Report joint fit status and failures before layout. Missing mates or zero samples mean incomplete. "
        "Check both sides, stock, motion and gap. Preserve pins. Verify retention and strength separately.",
        "Joint ids: " + ", ".join(JOINT_BY_ID),
        context(job_id)[:2200],
        ("Parts: " + ", ".join(parts)) if parts else "",
        ("Markup:\n" + job_summary(job_id)[-600:]) if job_summary(job_id) else "",
    ]))


def build_system(endpoint, inventory, store, job_id, query, compact=False):
    """Build the system prompt for one chat turn.

    compact=True delegates to compact_system. Otherwise concatenates the
    skill via prompts.chat_system, a JSON inventory (api_key stripped),
    and artifacts.context_packet for this job and query. store is unused
    here because the packet already includes the memory summary.
    """
    if compact:
        return compact_system(job_id, query)
    sys.path.insert(0, str(ROOT))
    from prompts import chat_system
    safe_endpoint = {k: v for k, v in dict(endpoint).items() if k != "api_key"}
    from artifacts import context_packet
    return chat_system(skill_text()) + "\n\n# Local inventory\n" + json.dumps({
        "model": safe_endpoint,
        "mcp": [{"name": s["name"], "ok": s["ok"], "tools": [t["tool"] for t in s["tools"]]} for s in inventory],
        "route": pipeline_route(),
        "sandbox": "pod",
        "offline": not bool(endpoint.get("remote") or endpoint.get("label") == "frontier"),
        "stl_inputs": sorted(str(p.relative_to(ROOT)) for p in (ROOT / "inputs").glob("*.stl")),
        "job_id": job_id,
    }, indent=2) + "\n\n# Job artifacts\n" + context_packet(job_id, query=query)


def post_chat(endpoint, payload):
    """POST an OpenAI-compatible chat completion and return the parsed JSON.

    Adds a Bearer token from endpoint["api_key"], .u1-frontier.json, or
    U1_FRONTIER_API_KEY when the endpoint is remote/frontier. Timeout 180s.
    """
    from urllib.request import Request, urlopen
    body = json.dumps(payload).encode()
    # post_chat adds a Bearer token from endpoint api_key, .u1-frontier.json, or
    # U1_FRONTIER_API_KEY when the endpoint is remote/frontier. Timeout 180s.
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    api_key = endpoint.get("api_key")
    if not api_key and (endpoint.get("remote") or endpoint.get("label") == "frontier"):
        frontier_path = ROOT / ".u1-frontier.json"
        if frontier_path.is_file():
            api_key = json.loads(frontier_path.read_text(encoding="utf-8")).get("api_key")
        api_key = api_key or os.environ.get("U1_FRONTIER_API_KEY")
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = Request(endpoint["chat_url"], data=body, method="POST", headers=headers)
    with urlopen(req, timeout=tuning().get("llm", "timeout")) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def parse_fallback(text):
    """Parse a JSON tool or final-answer object from model text.

    Strips a leading markdown fence if present. Returns the dict only when
    it contains "tool" or "final"; otherwise None. Used when native
    tool_calls are unavailable or the model stuffed JSON into content.
    """
    # parse_fallback strips a leading markdown fence, then json.loads.
    # The dict is returned only when it contains tool or final.
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[-1]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and ("tool" in data or "final" in data):
        return data
    return None


# ---------------------------------------------------------------------------
# Multi-turn tool loop
# ---------------------------------------------------------------------------

async def chat(messages, endpoint=None, job_id=None):
    """Run one Agentic CAD turn: memory, tools, and the model loop.

    Creates or touches the job, records user facts, lists MCP tools, and
    builds a two-message history (system + latest user text). Holds the
    qwen GPU session while _chat_turns runs. Returns
    {"reply", "transcript", "model", "job_id"}. Raises RuntimeError if no
    model endpoint is reachable.
    """
    # chat creates or touches the job, records user facts, lists MCP tools, and
    # builds a two-message history (system + latest user text).
    endpoint = endpoint or (await asyncio.to_thread(discover)).get("selected")
    if not endpoint:
        raise RuntimeError("No local model endpoint is reachable. Start a local server, then run make discover.")
    store = open_store()
    title = latest_user_text(messages)[:80]
    job_id = store.create_job(title=title, job_id=job_id)
    from artifacts import ensure_project_outputs
    ensure_project_outputs(job_id)
    for item in messages:
        if item.get("role") == "user":
            record_facts(store, job_id, extract_facts(item.get("content"), source="user"))
    inventory = await list_mcp_tools()
    compact = small_context()
    tools = compact_tools(inventory) if compact else openai_tools(inventory) + MEMORY_TOOLS
    query = latest_user_text(messages)
    from artifacts import record_request
    record_request(job_id, query)
    history = [
        {"role": "system", "content": await asyncio.to_thread(build_system, endpoint, inventory, store, job_id, query, compact)},
        {"role": "user", "content": query},
    ]
    transcript = []
    use_tools = True
    return await _chat_turns(endpoint, store, job_id, query, history, tools, transcript, use_tools, inventory, compact)


def compact_tools(inventory):
    """Keep only COMPACT_TOOLS from the workspace and Blender MCP servers."""
    # compact_tools keeps COMPACT_TOOLS from u1-workspace and blender only.
    # Memory tools are omitted in compact mode.
    keep = [{**s, "tools": [t for t in s["tools"] if t["tool"] in COMPACT_TOOLS and s["name"] in ("u1-workspace", "blender")]}
            for s in inventory]
    return openai_tools(keep)


def _local_turn(endpoint, payload):
    # Keep claim, inference and release on the same worker even if the HTTP client disconnects.
    with gpu_session(endpoint):
        return post_chat(endpoint, payload)


async def _chat_turns(endpoint, store, job_id, query, history, tools, transcript, use_tools, inventory, compact=False):
    """Inner loop: call the model, run tools, repeat until a final reply or MAX_TURNS.

    Rebuilds the system prompt each turn so memory and artifacts stay current.
    If post_chat fails while tools are enabled and not yet compact, switches
    to compact tools and retries. A second failure disables native tools and
    asks for JSON. Tool exceptions become {"error": ...} results so the model
    can recover. Tool result JSON is truncated (2500 compact / 8000 full).
    Memory tool calls are not passed to record_tool.
    """
    # Read once per request so a change mid-run does not shift the budget.
    turns = tuning().overrides("llm").get("max_turns", MAX_TURNS)
    extra = tuning().get("llm", "system_extra")
    params = sampling(endpoint)
    for _ in range(turns):
        history[0]["content"] = await asyncio.to_thread(build_system, endpoint, inventory, store, job_id, query, compact)
        if extra:
            history[0]["content"] += "\n\nExtra instructions from the user: " + extra
        if not use_tools:
            history[0]["content"] += (
                "\n\nIf you need a tool, reply with JSON only: "
                '{"tool":"server__name","arguments":{}} or {"final":"answer"}.'
            )
        payload = {
            "model": endpoint.get("model") or "local",
            "messages": history,
            **params,
        }
        if use_tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            data = await asyncio.to_thread(_local_turn, endpoint, payload)
        except Exception:
            if use_tools and not compact:
                compact = True
                tools = compact_tools(inventory)
                continue
            if use_tools:
                use_tools = False
                history[0]["content"] += (
                    "\n\nIf you need a tool, reply with JSON only: "
                    '{"tool":"server__name","arguments":{}} or {"final":"answer"}.'
                )
                continue
            raise
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls = message.get("tool_calls") or []
        content = message.get("content") or ""
        if not tool_calls:
            fallback = parse_fallback(content) if not use_tools or content.strip().startswith("{") else None
            # Fallback tool calls use id fallback and JSON-encoded arguments.
            if fallback and fallback.get("tool"):
                tool_calls = [{
                    "id": "fallback",
                    "function": {"name": openai_name(fallback["tool"]),
                                 "arguments": json.dumps(fallback.get("arguments") or {})},
                }]
            elif fallback and "final" in fallback:
                record_facts(store, job_id, extract_facts(fallback["final"], source="assistant"))
                return {"reply": fallback["final"], "transcript": transcript, "model": endpoint, "job_id": job_id}
            else:
                record_facts(store, job_id, extract_facts(content, source="assistant"))
                return {"reply": content, "transcript": transcript, "model": endpoint, "job_id": job_id}
        history.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        for call in tool_calls:
            original = call.get("function", {}).get("name", "")
            qualified = original_tool_name(inventory, original)
            args_raw = call.get("function", {}).get("arguments") or "{}"
            arguments = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            try:
                if qualified.startswith("memory__"):
                    result = call_memory(store, job_id, qualified, arguments)
                else:
                    result = await call_mcp(qualified, arguments, job_id=job_id)
            except Exception as exc:
                result = {"error": str(exc)[:1000]}
            if not qualified.startswith("memory__"):
                record_tool(store, job_id, qualified, arguments, result)
            transcript.append({"tool": qualified, "arguments": arguments, "result": result})
            history.append({
                "role": "tool",
                "tool_call_id": call.get("id", qualified),
                "content": json.dumps(result)[:2500 if compact else 8000],
            })
    reply = f"Stopped after the local turn limit of {turns}. Raise Max turns in Settings to allow more. Partial tool results are attached."
    record_facts(store, job_id, extract_facts(reply, source="assistant"))
    return {"reply": reply, "transcript": transcript, "model": endpoint, "job_id": job_id}


def chat_sync(messages, endpoint=None):
    """Synchronous wrapper around chat() for callers that are not already in asyncio."""
    return asyncio.run(chat(messages, endpoint))
