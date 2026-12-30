"""Runs in the separate diffusion environment to free VRAM before reconstruction.

Role
----
This is the fallback Flux CLI used when the loopback image endpoint is
down. It is meant to run under .text/bin/python so the diffusion weights
live in a short-lived process that exits before TripoSR or TRELLIS starts.

How it is started
-----------------
mini_pipeline.generate_image() launches:
  .text/bin/python reference.py <prompt> <dest.png>
when urllib raises URLError talking to U1_IMAGE_URL (default
http://127.0.0.1:47834). LoRA or img2img requests do not take this
fallback; they re-raise instead.

How it connects
---------------
It imports generate() from image_service.py, which claims the GPU, loads
Flux, writes the PNG, and unloads. argv[1] is the prompt; argv[2] is the
destination path. There is no argparse and no __main__ guard: importing
this module would immediately try to generate.
"""
import sys
from image_service import generate

# Positional CLI: prompt then destination. generate() writes the PNG and
# returns a result dict that this script ignores.
generate(sys.argv[1], sys.argv[2])
