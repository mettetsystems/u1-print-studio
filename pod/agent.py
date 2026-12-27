"""Tool-calling loop against a local OpenAI-compatible model and in-pod MCP servers."""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from discover import discover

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


async def call_mcp(qualified, arguments):
    server_name, tool_name = qualified.split("__", 1)
    server = next(item for item in load_servers() if item["name"] == server_name)
    params = StdioServerParameters(command=server["command"][0], args=server["command"][1:],
                                   env={**os.environ, "U1_ROOT": str(ROOT), "U1_OFFLINE": "1"})
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            result = await client.call_tool(tool_name, arguments or {})
            if result.isError:
                raise RuntimeError(str(result.content)[:2000])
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
    return lookup.get(name, name)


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


async def chat(messages, endpoint=None):
    endpoint = endpoint or discover().get("selected")
    if not endpoint:
        raise RuntimeError("No local model endpoint is reachable. Start a local server, then run make discover.")
    inventory = await list_mcp_tools()
    tools = openai_tools(inventory)
    sys.path.insert(0, str(ROOT))
    from prompts import chat_system
    system = chat_system(skill_text()) + "\n\n# Local inventory\n" + json.dumps({
        "model": endpoint,
        "mcp": [{"name": s["name"], "ok": s["ok"], "tools": [t["tool"] for t in s["tools"]]} for s in inventory],
        "route": pipeline_route(),
        "sandbox": "pod",
        "offline": not bool(endpoint.get("remote") or endpoint.get("label") == "frontier"),
        "stl_inputs": sorted(str(p.relative_to(ROOT)) for p in (ROOT / "inputs").glob("*.stl")),
    }, indent=2)
    history = [{"role": "system", "content": system}] + list(messages)
    transcript = []
    use_tools = True
    for _ in range(MAX_TURNS):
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
                return {"reply": fallback["final"], "transcript": transcript, "model": endpoint}
            else:
                return {"reply": content, "transcript": transcript, "model": endpoint}
        history.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        for call in tool_calls:
            original = call.get("function", {}).get("name", "")
            qualified = original_tool_name(inventory, original)
            args_raw = call.get("function", {}).get("arguments") or "{}"
            arguments = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            try:
                result = await call_mcp(qualified, arguments)
            except Exception as exc:
                result = {"error": str(exc)[:1000]}
            transcript.append({"tool": qualified, "arguments": arguments, "result": result})
            history.append({
                "role": "tool",
                "tool_call_id": call.get("id", qualified),
                "content": json.dumps(result)[:8000],
            })
    return {"reply": "Stopped after the local turn limit. Partial tool results are attached.",
            "transcript": transcript, "model": endpoint}


def chat_sync(messages, endpoint=None):
    return asyncio.run(chat(messages, endpoint))
