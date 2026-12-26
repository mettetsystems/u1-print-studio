"""Exercise the real local CAD server and retain example parts for the viewer."""
import asyncio
import json
import sys
from pathlib import Path

import trimesh
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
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
                data = result.structuredContent or json.loads(result.content[0].text)
                for part in data['parts'].values():
                    mesh = trimesh.load(part['stl'])
                    assert mesh.is_volume, part
                    assert max(abs(mesh.extents - part['size_mm'])) < .05, part
                    assert Path(part['step']).stat().st_size > 0
                    print(part['stl'], mesh.extents.round(3))


if __name__ == '__main__':
    asyncio.run(main())
