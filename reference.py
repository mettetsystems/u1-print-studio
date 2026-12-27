"""Runs in the separate diffusion environment to free VRAM before reconstruction."""
import sys
from image_service import generate

generate(sys.argv[1], sys.argv[2])
