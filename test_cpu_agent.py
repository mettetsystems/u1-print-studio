"""Endpoint integration. Real stdio MCP servers, simulated provider, no hosted requests."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import cpu_agent
import studio


class Endpoint(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, U1_CAD_ONLY="1", U1_AI_URL="http://127.0.0.1:9888/v1",
                         U1_AI_MODEL="test-model", U1_AI_KEY="test-secret")
        env.start()
        self.addCleanup(env.stop)
        for key in ("U1_FREECAD_MCP", "U1_BLENDER_MCP", "U1_PYTHON"):
            os.environ.pop(key, None)
        self.enterContext(patch.object(studio, "CAD_ONLY", True))
        self.addCleanup(cpu_agent.sessions.clear)

    async def test_local_bridge(self):
        responses = []

        async def fake(client, url, json):
            self.assertEqual(url, "http://127.0.0.1:9888/v1/chat/completions")
            self.assertEqual(client.headers["Authorization"], "Bearer test-secret")
            self.assertEqual(json["model"], "test-model")
            self.assertNotIn("test-secret", str(json))
            self.assertNotIn("u1_photo", str(json))
            if not responses:
                names = [t["function"]["name"] for t in json["tools"]]
                for name in ("blender__run_script", "freecad__run_script", "u1_cad__make_spacer"):
                    self.assertIn(name, names)
                calls = [("blender__blender_status", "{}"), ("freecad__freecad_status", "{}"),
                         ("u1_cad__make_spacer", '{"outer_mm":24,"bore_mm":6,"height_mm":4}')]
                message = {"role": "assistant", "tool_calls": [
                    {"type": "function", "id": str(i), "function": {"name": name, "arguments": args}}
                    for i, (name, args) in enumerate(calls)]}
            else:
                results = [m["content"] for m in json["messages"] if m["role"] == "tool"]
                self.assertEqual(len(results), 3)
                self.assertIn("available", results[0])
                self.assertIn("available", results[1])
                self.assertIn("spacer.stl", results[2])
                message = {"role": "assistant", "content": "Spacer ready"}
            responses.append(message)
            return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [{"message": message}]})

        self.assertNotIn("U1_AI_KEY", cpu_agent.agent.mcp_environment())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=studio.app), base_url="http://localhost") as ui:
            self.assertEqual((await ui.post("/ai/turn", json={})).status_code, 401)
            ui.headers["Authorization"] = "Bearer " + studio.TOKEN
            status = (await ui.post("/ai/status", json={})).json()
            self.assertNotIn("test-secret", str(status))
            self.assertTrue(all(server["ok"] for server in status["servers"]), status)
            with patch.object(httpx.AsyncClient, "post", fake):
                response = await ui.request("POST", "/ai/turn", json={"prompt": "Make a spacer"})
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual(result["reply"], "Spacer ready")
            self.assertEqual({f["name"] for f in result["files"]}, {"spacer.step", "spacer.stl"})
            for file in result["files"]:
                self.assertGreater(len((await ui.get(file["url"])).content), 100)

    async def test_review_bound_to_one_call(self):
        async def model(client, session, url, model):
            if session.turns == 1:
                session.calls = [("a", "freecad__run_script", '{"script":"print(42)"}')]
            return "Done"

        inventory = [{"tools": [{"server": "freecad", "name": "freecad__run_script"}]}]
        with patch.object(cpu_agent.agent, "list_mcp_tools", AsyncMock(return_value=inventory)), \
                patch.object(cpu_agent, "completion", model), \
                patch.object(cpu_agent.agent, "call_mcp", AsyncMock(return_value={})) as call:
            first = await cpu_agent.turn({"prompt": "Build a part"})
            call.assert_not_awaited()
            self.assertEqual(first["arguments"]["script"], "print(42)")
            decision = dict(session=first["session"], review=first["review"], allow=True)
            with self.assertRaises(ValueError):
                await cpu_agent.turn(dict(decision, review="wrong"))
            call.assert_not_awaited()
            await cpu_agent.turn(decision)
            call.assert_awaited_once_with("freecad__run_script", {"script": "print(42)"}, job_id=first["session"])
            with self.assertRaises(ValueError):
                await cpu_agent.turn(decision)

    async def test_responses_format(self):
        session = cpu_agent.Session()
        data = {"output": [{"type": "function_call", "call_id": "c", "name": "blender__scene_info", "arguments": "{}"}]}
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=data))) as client:
            await cpu_agent.completion(client, session, "https://example.invalid/v1/responses", "test")
        self.assertEqual(session.calls, [("c", "blender__scene_info", "{}")])

    async def test_bpy_when_installed(self):
        if not (Path("vendor/roxy-blender/bpy")).exists():
            self.skipTest("Optional Blender runtime absent")
        result = await cpu_agent.agent.call_mcp("blender__run_script", {"script": "import bpy; print('CAD OK', bpy.app.version)"})
        self.assertIn("CAD OK", result["log"])
