"""Photo reconstruction MCP. Runs only when local GPU weights are already mounted."""
import json
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from mcp_runtime import ROOT

server = FastMCP("u1-photo")


def weights_ready():
    model = ROOT / "models/TripoSR/model.ckpt"
    vendor = ROOT / "vendor/TripoSR/run.py"
    return model.is_file() and vendor.is_file()


@server.tool()
def photo_status() -> dict:
    """Report whether local TripoSR weights and code are mounted."""
    cuda = os.environ.get("NVIDIA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    return {
        "available": weights_ready(),
        "weights": str(ROOT / "models/TripoSR"),
        "cuda_hint": cuda or "",
        "note": "GPU downloads stay explicit. This server never fetches weights.",
    }


@server.tool()
def generate(filename: str, longest_mm: float = 100, resolution: int = 256) -> dict:
    """Generate a preview STL from one PNG or JPEG already stored in inputs/."""
    if not weights_ready():
        raise RuntimeError("Local reconstruction weights are not mounted. Use CAD or Blender.")
    sys.path.insert(0, str(ROOT))
    from pipeline import generate as run
    return run(filename, longest_mm, resolution)


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        print(json.dumps(photo_status()))
    else:
        server.run(transport="stdio")
