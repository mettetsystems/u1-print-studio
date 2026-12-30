"""Exercise the real local CAD server and retain example parts for the viewer."""
# ---------------------------------------------------------------------------
# Role
# ---------------------------------------------------------------------------
# Integration check for make test-mcp. Spawns cad_tools.py over MCP stdio,
# calls make_spacer and make_hinge with the README example millimetres, and
# keeps the written STEP/STL files under outputs/ so the studio viewer can
# open them. Does not register the server with Codex.
#
# How it connects
# ---------------
# cad_tools.py is the MCP server (FastMCP U1 CAD). Each tool returns a
# design dict whose parts map includes stl, step and size_mm. trimesh
# reloads each STL to confirm a closed volume and extents within 0.05 mm
# of the reported size. cad_tools.py --test is a separate in-process STEP
# round-trip used by make test-cad.
# ---------------------------------------------------------------------------
import asyncio
import json
import sys
from pathlib import Path

import trimesh
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    """Run the two CAD tools and assert mesh quality.

    Inputs: none. Uses sys.executable and cad_tools.py beside this file.
    Outputs: prints each STL path and rounded extents.
    Side effects: starts the MCP subprocess; cad_tools writes a new
    outputs/<uuid>/ folder per tool call. Raises AssertionError on a
    missing tool, tool error, non-volume mesh, size mismatch, or empty STEP.
    Units: millimetres. Spacer is 24 mm outer, 6 mm bore, 4 mm high.
    Hinge is 36 mm long, 4 mm pin, 2 mm wall, 0.25 mm clearance, 16 mm leaf.
    """
    server = StdioServerParameters(command=sys.executable,
                                  args=[str(Path(__file__).with_name('cad_tools.py'))])
    examples = {
        'make_spacer': dict(outer_mm=24, bore_mm=6, height_mm=4),
        'make_hinge': dict(length_mm=36, pin_mm=4, wall_mm=2,
                           clearance_mm=.25, leaf_mm=16),
    }
    async with stdio_client(server) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            names = {t.name for t in (await client.list_tools()).tools}
            assert names.issuperset(examples), names
            for name, params in examples.items():
                result = await client.call_tool(name, params)
                assert not result.isError, result.content
                # Prefer structuredContent; fall back to the first text block.
                data = result.structuredContent or json.loads(result.content[0].text)
                for part in data['parts'].values():
                    mesh = trimesh.load(part['stl'])
                    assert mesh.is_volume, part
                    assert max(abs(mesh.extents - part['size_mm'])) < .05, part
                    assert Path(part['step']).stat().st_size > 0
                    print(part['stl'], mesh.extents.round(3))


if __name__ == '__main__':
    asyncio.run(main())
