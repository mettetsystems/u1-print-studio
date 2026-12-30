"""Photo reconstruction MCP. Runs only when local GPU weights are already mounted."""
# Role: stdio MCP server "u1-photo" that wraps pipeline.generate for TripoSR.
# Invoked by pod/agent.py from pod/mcp.json. Containerfile runs
# `python pod/mcp_photo.py --test` at image build; that test only checks
# photo_status and does not require weights.
# weights_ready() needs models/TripoSR/model.ckpt and vendor/TripoSR/run.py.
# The default pod image does not download those; they must already be on disk
# and visible under U1_ROOT. generate() accepts a filename in inputs/, not a
# path. Tool docstrings are sent to the model; leave them unchanged.
# This server never downloads weights. CUDA visibility is reported as a hint
# from NVIDIA_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES.

import json
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from mcp_runtime import ROOT

# FastMCP server name advertised to agent.py.
server = FastMCP("u1-photo")


def weights_ready():
    """Return True when TripoSR weights and vendor code are both present.

    Inputs: none. Checks ROOT/models/TripoSR/model.ckpt and
    ROOT/vendor/TripoSR/run.py.
    Output: bool.
    Side effects: filesystem stats only.
    """
    # weights_ready requires both the checkpoint file and vendor/TripoSR/run.py.
    # The default pod image does not download those; they must already be on disk.
    model = ROOT / "models/TripoSR/model.ckpt"
    # run.py is the TripoSR entry point that pipeline.generate later invokes.
    vendor = ROOT / "vendor/TripoSR/run.py"
    # Both paths must be regular files. Directories or missing files return False.
    return model.is_file() and vendor.is_file()


# Status only. available follows weights_ready(); cuda_hint may be empty.
@server.tool()
def photo_status() -> dict:
    """Report whether local TripoSR weights and code are mounted."""
    # photo_status is read-only. cuda_hint prefers NVIDIA_VISIBLE_DEVICES, then
    # CUDA_VISIBLE_DEVICES, and may be an empty string. It is a hint, not a probe.
    cuda = os.environ.get("NVIDIA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    return {
        # available follows weights_ready() only; CUDA visibility is reported separately.
        "available": weights_ready(),
        "weights": str(ROOT / "models/TripoSR"),
        "cuda_hint": cuda or "",
        "note": "GPU downloads stay explicit. This server never fetches weights.",
    }


# Calls pipeline.generate. longest_mm and resolution are validated there
# (0 < size <= 1000, resolution in 128/256/384/512). Writes outputs/<uuid>/.
@server.tool()
def generate(filename: str, longest_mm: float = 100, resolution: int = 256) -> dict:
    """Generate a preview STL from one PNG or JPEG already stored in inputs/."""
    # generate: filename is a bare name in inputs/, not a path. longest_mm defaults
    # to 100. resolution defaults to 256. pipeline.generate validates 0 < size <= 1000
    # and resolution in 128/256/384/512, and writes outputs/<uuid>/.
    if not weights_ready():
        # Fail closed and point the model at CAD or Blender instead of downloading.
        raise RuntimeError("Local reconstruction weights are not mounted. Use CAD or Blender.")
    sys.path.insert(0, str(ROOT))
    # Import after the path insert. run() also checks that filename is a PNG/JPEG
    # in inputs/, is not a symlink, and is a single path component.
    from pipeline import generate as run
    return run(filename, longest_mm, resolution)


if __name__ == "__main__":
    # --test prints photo_status JSON and does not start stdio MCP.
    if sys.argv[1:] == ["--test"]:
        print(json.dumps(photo_status()))
    else:
        server.run(transport="stdio")
