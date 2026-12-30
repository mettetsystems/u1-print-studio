"""Tool-calling loop against a local OpenAI-compatible model and in-pod MCP servers."""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from discover import discover
from memory import extract_facts, open_store, record_facts, record_tool

ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()
SKILL = ROOT / ".agents/skills/u1-design-local/SKILL.md"
HUMANOID = ROOT / ".agents/skills/u1-design/humanoid.md"
MCP = Path(__file__).resolve().parent / "mcp.json"
MAX_TURNS = 10


def pipeline_route():
    from urllib.request import urlopen
    try:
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
    text = SKILL.read_text(encoding="utf-8")
    if HUMANOID.is_file():
        text += "\n\n# Bundled figure workflow\n\n" + HUMANOID.read_text(encoding="utf-8")
    return text


def load_servers():
    data = json.loads(MCP.read_text(encoding="utf-8"))
    servers = []
    python = os.environ.get("U1_PYTHON", sys.executable)
    for item in data["servers"]:
        command = [python if part == "python" else part for part in item["command"]]
        script = command[1]
        if not Path(script).is_absolute():
            command[1] = str((ROOT / script).resolve())
        servers.append({"name": item["name"], "command": command})
    return servers


async def list_mcp_tools():
    inventory = []
    for server in load_servers():
        params = StdioServerParameters(command=server["command"][0], args=server["command"][1:],
                                       env={**os.environ, "U1_ROOT": str(ROOT), "U1_OFFLINE": "1"})
        try:
            async with stdio_client(params) as (reader, writer):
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
                    inventory.append({"name": server["name"], "ok": True, "tools": tools})
        except Exception as exc:
            inventory.append({"name": server["name"], "ok": False, "error": str(exc)[:400], "tools": []})
    return inventory


async def call_mcp(qualified, arguments, job_id=None):
    server_name, tool_name = qualified.split("__", 1)
    server = next(item for item in load_servers() if item["name"] == server_name)
    env = {**os.environ, "U1_ROOT": str(ROOT), "U1_OFFLINE": "1"}
    if job_id:
        env["U1_JOB_ID"] = str(job_id)
    params = StdioServerParameters(command=server["command"][0], args=server["command"][1:],
                                   env=env)
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            result = await client.call_tool(tool_name, arguments or {})
    # Raise outside the client context so the tool's own message survives.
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


def openai_name(name):
    return name.replace("-", "_")


def openai_tools(inventory):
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
    lookup = {openai_name(tool["name"]): tool["name"] for server in inventory for tool in server["tools"]}
    lookup.update({
        "memory_read": "memory__read",
        "memory_write": "memory__write",
        "memory_search": "memory__search",
        "memory_forget": "memory__forget",
    })
    return lookup.get(name, name)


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
    arguments = arguments or {}
    if name == "memory__read":
        return {"job_id": job_id, "summary": store.summary(job_id), "records": store.read(job_id)}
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


def gpu_session(role="qwen"):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from gpu_coord import remote_occupy
    return remote_occupy(role)


def complete_text(prompt, endpoint=None):
    import re
    endpoint = endpoint or discover().get("selected")
    if not endpoint:
        raise RuntimeError("No local model endpoint is reachable.")
    with gpu_session("qwen"):
        return _complete_text(prompt, endpoint)


def _complete_text(prompt, endpoint):
    import re
    data = post_chat(endpoint, {
        "model": endpoint.get("model") or "local",
        "messages": [
            {"role": "system", "content": "Write only the reconstruction-ready Flux subject brief. No preamble."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    })
    text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise RuntimeError("The local model returned an empty image brief")
    return text


def complete_json(prompt, endpoint=None):
    import re
    endpoint = endpoint or discover().get("selected")
    if not endpoint:
        raise RuntimeError("No local model endpoint is reachable.")
    with gpu_session("qwen"):
        data = post_chat(endpoint, {
            "model": endpoint.get("model") or "local",
            "messages": [
                {"role": "system", "content": "You edit articulation plans for 3D printed figures. Reply with JSON only."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        })
    text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def draft_brief(user_text, feedback="", previous="", packet=""):
    request = " ".join(str(user_text or "").split())
    artifact_note = f"\nCurrent job artifacts:\n{packet}" if packet else ""
    if feedback:
        ask = (
            "Revise this reconstruction-ready Flux brief from the draft artifacts and user feedback.\n"
            f"Original request: {request}\n"
            f"Previous brief: {previous or request}\n"
            f"User feedback: {feedback}\n"
            "Revise the selected draft image. Keep one isolated printable object, three-quarter view, full silhouette, plain background."
            + artifact_note
        )
    else:
        ask = (
            "Make an initial best-guess reconstruction-ready Flux brief for this design request.\n"
            f"Request: {request}\n"
            "Keep one isolated printable object, three-quarter view, full silhouette, plain background, thick features, stable base."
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
    for item in reversed(messages):
        if item.get("role") == "user":
            return str(item.get("content") or "")
    return ""


COMPACT_TOOLS = {"inspect_stl", "adjust_stl", "boolean_stl", "add_joint", "locate_on_object", "joint_draft",
                 "list_joints", "write_file", "run_cadquery", "read_file", "import_stl", "export_stl"}


def small_context():
    try:
        return bool(json.loads((ROOT / "pod" / "sandbox.json").read_text(encoding="utf-8")).get("dev"))
    except (OSError, ValueError):
        return False


def compact_system(job_id, query):
    """Short instructions that fit the developer model's context window."""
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
        "Mirrored pairs share one joint entry; split a part only on request with joint_draft guide 'split <part>'. "
        "Use joint_draft to create, guide or build the project's joint plan.",
        "Joint ids: " + ", ".join(JOINT_BY_ID),
        context(job_id)[:2200],
        ("Parts: " + ", ".join(parts)) if parts else "",
        ("Markup:\n" + job_summary(job_id)[-600:]) if job_summary(job_id) else "",
    ]))


def build_system(endpoint, inventory, store, job_id, query, compact=False):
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
    from urllib.request import Request, urlopen
    body = json.dumps(payload).encode()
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
    with urlopen(req, timeout=180) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def parse_fallback(text):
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


async def chat(messages, endpoint=None, job_id=None):
    endpoint = endpoint or discover().get("selected")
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
        {"role": "system", "content": build_system(endpoint, inventory, store, job_id, query, compact)},
        {"role": "user", "content": query},
    ]
    transcript = []
    use_tools = True
    with gpu_session("qwen"):
        return await _chat_turns(endpoint, store, job_id, query, history, tools, transcript, use_tools, inventory, compact)


def compact_tools(inventory):
    keep = [{**s, "tools": [t for t in s["tools"] if t["tool"] in COMPACT_TOOLS and s["name"] in ("u1-workspace", "blender")]}
            for s in inventory]
    return openai_tools(keep)


async def _chat_turns(endpoint, store, job_id, query, history, tools, transcript, use_tools, inventory, compact=False):
    for _ in range(MAX_TURNS):
        history[0]["content"] = build_system(endpoint, inventory, store, job_id, query, compact)
        if not use_tools:
            history[0]["content"] += (
                "\n\nIf you need a tool, reply with JSON only: "
                '{"tool":"server__name","arguments":{}} or {"final":"answer"}.'
            )
        payload = {
            "model": endpoint.get("model") or "local",
            "messages": history,
            "temperature": 0.2,
        }
        if use_tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            data = post_chat(endpoint, payload)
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
    reply = "Stopped after the local turn limit. Partial tool results are attached."
    record_facts(store, job_id, extract_facts(reply, source="assistant"))
    return {"reply": reply, "transcript": transcript, "model": endpoint, "job_id": job_id}


def chat_sync(messages, endpoint=None):
    return asyncio.run(chat(messages, endpoint))
