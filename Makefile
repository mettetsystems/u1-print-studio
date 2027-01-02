# GNU Make interface for U1 Print Studio. Run from the repository root.
# `make` / `make help` lists documented targets. CPU-only laptop work uses
# `make setup` and `make run` (desktop.sh). GPU desktop work uses `make setup-gpu`
# and `make run-gpu`. The disconnected skill pod uses `make install`, `make pod`,
# `make pod-dev`, `make pod-build`, and `make pod-stop`. GPU environments stay
# explicit: setup-python, setup-text, setup-image, setup-trellis, setup-partcrafter,
# setup-vllm. MCP registration with Codex is also explicit.
# Help text is parsed from recipe lines that contain the two-hash marker; new
# comments in this file must not use that marker.
# U1_PORT is exported so studio.py and child processes share one loopback port.
# Default 47831 is the desktop studio. The pod studio listens on 47832 (pod YAML).
# ORCA_BIN is exported for `make register-orca`.

.DEFAULT_GOAL := help
export U1_PORT ?= 47831
export ORCA_BIN
.PHONY: help setup run setup-gpu run-gpu setup-image setup-text setup-python setup-partcrafter setup-vllm setup-orca image pipeline gpu-coord test test-ui test-cad test-gpu test-mcp test-pipeline register-cad register-gpu register-freecad register-blender register-orca mcp-list install discover pod pod-dev pod-build pod-stop test-pod pod-save

# Print targets whose recipe comments use the two-hash help marker.
help: ## List project commands
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-18s %s\n", $$1, $$2}' Makefile

# CPU-only CadQuery environment in .cad. No CUDA, no model weights.
setup: ## Install CPU-only CAD tools
	bash desktop.sh setup-cad
	.cad/bin/python vendor_assets.py setup

# CPU-only studio on U1_PORT. desktop.sh sets U1_CAD_ONLY=1 and runs studio.py
# with .cad/bin/python.
run: ## Start CPU-only studio (override with U1_PORT=47832)
	bash desktop.sh cad

# User-local CPython 3.11 under vendor/python when python3.11 is not already on PATH.
setup-python: ## Install a user-local Python 3.11 for GPU environments
	bash setup-python.sh

# Full desktop GPU stack: TripoSR .venv, Flux .text, and CadQuery .cad.
# Does not install PartCrafter, TRELLIS.2, or vLLM.
setup-gpu: ## Install full desktop stack including CAD and GPU models
	bash desktop.sh setup

# GPU studio on U1_PORT. desktop.sh pins CUDA_VISIBLE_DEVICES to the RTX 5090
# UUID unless that variable is already set, then runs .venv/bin/python studio.py.
run-gpu: ## Start GPU studio
	bash desktop.sh studio

# TripoSR reconstruction environment only (.venv). Invokes setup.sh.
setup-image: ## Install only the GPU image-to-3D environment
	bash setup.sh

# Second reconstruction option. Native CUDA extensions; weights under models/.
setup-trellis: ## Install TRELLIS.2-4B as a second image-to-3D option
	bash setup-trellis.sh

# FLUX.1 Schnell and FLUX.2 Klein / Diffusers environment in .text.
setup-text: ## Install only the text-to-image environment
	bash setup-text.sh

# PartCrafter environment in .partcrafter plus local weights.
setup-partcrafter: ## Install PartCrafter and download its local weights
	bash setup-partcrafter.sh

# vLLM plus vLLM-Omni and the GGUF plugin in .vllm.
setup-vllm: ## Install vLLM-Omni for the load/unload image endpoint
	bash setup-vllm.sh

# Loopback image endpoint (default port 47834). Loads Flux, then unloads it.
image: ## Start the local image endpoint that loads and offloads between tasks
	$(or $(wildcard .text/bin/python),python3) image_service.py

# Loopback image-to-3D-to-parts pipeline (default port 47833).
pipeline: ## Start the local image to 3D to parts pipeline service
	$(or $(wildcard .cad/bin/python),python3) pipeline_service.py

# Loopback GPU coordinator (default port 47835). Hands the 5090 to one tenant.
gpu-coord: ## Start the loopback GPU coordinator for Qwen, Flux and PartCrafter
	python3 gpu_coord.py

.PHONY: repair stress-part inspect-gcode
export STL FIXED FORCE E_MPA POISSON GCODE
export GRID ?= 10

repair: ## Repair a separate STL copy and check it (STL=path)
	@test -f "$$STL" || { echo 'Supply STL=path/to/part.stl'; exit 1; }
	.cad/bin/python plate_tools.py repair "$$STL"

stress-part: ## Compare elastic deformation (STL=path FIXED=x- FORCE=0,0,-5 E_MPA=2000 POISSON=0.35 GRID=10)
	@test -f "$$STL" && test -n "$$FIXED" && test -n "$$FORCE" && test -n "$$E_MPA" && test -n "$$POISSON" || { echo 'Supply STL, FIXED, FORCE, E_MPA and POISSON'; exit 1; }
	.cad/bin/python stress_part.py "$$STL" "$$FIXED" "$$FORCE" "$$E_MPA" "$$POISSON" "$$GRID"

inspect-gcode: ## Check a plain text slice without executing it (GCODE=path)
	@test -f "$$GCODE" || { echo 'Supply GCODE=path/to/slice.gcode'; exit 1; }
	python3 inspect_gcode.py "$$GCODE"

.PHONY: offline-skill test-skill roxy-plates plates

plates: ## Arrange a folder of individual STLs for Orca (PARTS=path/to/print-parts)
	node plates.js
# Regenerates Roxy plate STLs from local exports. Requires the .cad environment.
roxy-plates: ## Rebuild wide and two-print Orca plates from local Roxy exports
	.cad/bin/python outputs/roxy/plates.py

# Rewrites the offline skill ZIP after the shared humanoid guide changes.
offline-skill: ## Sync the humanoid guide and rebuild the air-gapped skill bundle
	python3 offline/package_skill.py

# Read-only check of the standalone prompt, archive, and checksums.
test-skill: ## Check the standalone prompt, archive and checksums
	python3 offline/package_skill.py --check

# Local suite used after CPU setup. Does not run test-gpu or test-mcp.
test: test-ui test-cad test-skill test-pod test-pipeline test-recovery test-stress ## Run local tests with Node and CadQuery

# Node checks for the WebGL viewer, parts planner, and pod markup helpers.
test-ui: ## Test viewer and parts planner
	node viewer.test.js
	node sheet.test.js
	node pod/markup.test.js
	node pod/editor.test.js
	node pod/health.test.js

# CadQuery unit tests plus cad_tools.py --test (STEP round trips).
test-cad: ## Test CPU studio, geometry and STEP exports
	.cad/bin/python -m unittest test_local test_joints test_fit test_editor test_character test_print_tools
	.cad/bin/python cad_tools.py --test

# GPU environment smoke test. pipeline.py --test exports STL without inference.
test-gpu: ## Test desktop environment and STL export without inference
	.venv/bin/python -m unittest test_local
	.venv/bin/python pipeline.py --test

# Spawns the local CAD MCP and writes example STEP/STL files under outputs/.
test-mcp: ## Test local CAD, AI endpoint bridge and MCP tools
	.cad/bin/python check_cad_mcp.py
	.cad/bin/python -m unittest test_cpu_agent

# Registers cad_tools.py as Codex MCP u1-cad. Requires make setup first.
register-cad: ## Register CAD MCP with Codex
	bash register-mcp.sh cad

# Registers the GPU reconstruction MCP. desktop.sh mcp selects the 5090, then
# runs pipeline.py --mcp from .venv.
register-gpu: ## Register GPU reconstruction MCP with Codex
	codex mcp add U1-Print-Studio -- "$$PWD/desktop.sh" mcp

# Third-party FreeCAD MCP via uvx. Needs uv, FreeCAD, and the FreeCAD add-on.
register-freecad: ## Register FreeCAD MCP with Codex
	bash register-mcp.sh freecad

# Third-party Blender MCP via uvx. Needs uv and a running Blender add-on.
register-blender: ## Register Blender MCP with Codex
	bash register-mcp.sh blender

# ORCA_BIN must be an absolute path to an existing executable orca-slicer-mcp.
register-orca: ## Register Orca MCP with ORCA_BIN=/absolute/path/to/orca-slicer-mcp
	bash register-mcp.sh orca "$$ORCA_BIN"

# Lists Codex MCP servers already registered on this machine.
mcp-list: ## List configured Codex MCP servers
	codex mcp list

# Official Snapmaker Orca AppImage, extracted under vendor/orca. Required
# before make install, make pod-build and make pod.
setup-orca: ## Install the verified Snapmaker Orca AppImage for the studio and pod
	bash setup-orca.sh

# Interactive (or U1_INSTALL_YES=1) wizard: pod image, endpoint discovery,
# optional GPU installs, and pod/pod.generated.yaml. Requires Snapmaker Orca.
install: setup-orca ## Run the install wizard for the skill image, local models and GPU components
	bash pod/install.sh

# Probes local OpenAI-compatible servers and writes pod/runtime.json.
discover: ## Probe local OpenAI-compatible model endpoints
	python3 pod/discover.py --save

# Starts leftover-stop, model_boot.py, host pipeline/image/GPU services, then
# the pod from pod/pod.generated.yaml. Requires make install first.
pod: ## Start the disconnected local skill pod
	bash pod/run.sh

# Same as pod, with U1_DEV=1 so run.sh and model_boot.py use the 7B GGUF and
# smaller Flux drafts.
pod-dev: ## Start the pod with smaller developer models that fit beside a rebuild
	U1_DEV=1 bash pod/run.sh

# Stops the pod and host studio services before rebuilding the image so the
# build does not compete with those processes for memory.
pod-build: setup-orca ## Rebuild the pod image after stopping the pod and local studio services
	$(MAKE) pod-mounts
	$(MAKE) check-pod-assets
	bash pod/stop.sh
	podman build -t localhost/u1-design-local:offline -f pod/Containerfile .

# Stops the pod, Qwen/llama/vLLM, Flux, pipeline, GPU coordinator, and child
# reconstruction jobs. Marks interrupted pipeline jobs failed.
pod-stop: ## Stop the pod, Qwen, Flux, pipeline and GPU coordinator
	bash pod/stop.sh

# Discovery, skill packaging, and MCP inventory checks. No GPU inference.
test-pod: ## Check local discovery, skill packaging and MCP inventory
	.cad/bin/python pod/test_pod.py

# GPU assignment and part-export checks without running Flux or reconstruction.
test-pipeline: ## Check GPU assignment and part export without inference
	.cad/bin/python mini_pipeline.py --test
	.cad/bin/python -m unittest test_pipeline test_settings test_vendors test_image_profiles

# Saves localhost/u1-design-local:offline to u1-design-local-offline.tar.
# Prefers podman, then docker.
pod-save: ## Export the local skill image for an air-gapped copy
	@test -n "$$(command -v podman || command -v docker)" || { echo 'Need Podman or Docker'; exit 1; }
	$$(command -v podman || command -v docker) save -o u1-design-local-offline.tar localhost/u1-design-local:offline

.PHONY: setup-blender blender-script
# Optional Blender 4.5 Python module under vendor/roxy-blender. Separate from
# the pod's system Blender. Requires make setup (.cad) first.
setup-blender: ## Install isolated Blender 4.5 Python runtime after make setup
	.cad/bin/python -m pip install --target vendor/roxy-blender --upgrade 'bpy==4.5.18' 'numpy<2'

export SCRIPT
# Runs a trusted local script with the bpy target on PYTHONPATH. SCRIPT is
# required. BLENDER_USER_RESOURCES keeps Blender config under vendor/roxy-config.
blender-script: ## Run a trusted local Blender script with SCRIPT=path/to/file.py
	@test -n "$$SCRIPT" || { echo 'Supply SCRIPT=path/to/file.py'; exit 2; }
	BLENDER_USER_RESOURCES="$$PWD/vendor/roxy-config" PYTHONPATH="$$PWD/vendor/roxy-blender" .cad/bin/python "$$SCRIPT"

.PHONY: doctor status benchmark test-recovery test-stress
doctor: ## Check CPU dependencies and report optional GPU assets
	python3 diagnostics.py doctor

status: ## Show local service health, GPU usage and memory
	python3 diagnostics.py status

benchmark: ## Time CPU job persistence and summarize recorded stage durations
	python3 diagnostics.py benchmark

test-recovery: ## Test job recovery, cancellation and GPU handoffs without inference
	.cad/bin/python -m unittest test_runtime.Recovery

test-stress: ## Exercise concurrent submissions and dashboard refreshes without inference
	.cad/bin/python -m unittest test_runtime.Stress

.PHONY: test-fit
test-fit: ## Test joint placement, clearance, motion and revisions on CPU
	.cad/bin/python -m unittest test_fit

.PHONY: test-orca
test-orca: ## Test bundled Orca MCP on a temporary spacer using the installed slicer
	.cad/bin/python check_orca_mcp.py

.PHONY: setup-freecad test-freecad
setup-freecad: ## Install the verified FreeCAD console in vendor/ on Linux x86_64
	bash setup-freecad.sh

test-freecad: ## Test local FreeCAD MCP document creation, mesh import and STEP export
	.cad/bin/python check_freecad_mcp.py

.PHONY: register-freecad-local
register-freecad-local: ## Register the bundled headless FreeCAD MCP with Codex
	@test -x .cad/bin/python || { echo 'Run make setup first'; exit 1; }
	codex mcp add u1-freecad --env U1_CAD_ONLY=1 --env U1_ROOT="$(CURDIR)" -- "$(CURDIR)/.cad/bin/python" "$(CURDIR)/pod/mcp_freecad.py"

.PHONY: check-vendors check-pod-assets pod-mounts
pod-mounts: ## Add the staged Orca mount to an older installed pod without restarting it
	python3 vendor_assets.py pod-mounts

check-vendors: ## Check host vendor assets without installing anything
	python3 vendor_assets.py host

check-pod-assets: ## Validate build inputs and configured host mounts before stopping services
	$(if $(wildcard .cad/bin/python),.cad/bin/python,python3) vendor_assets.py build

.PHONY: setup-profile
PROFILE ?= balanced
setup-profile: ## Download one image profile after setup-text (PROFILE=fast|balanced|quality|legacy)
	@test -x .text/bin/python || { echo "Run make setup-text first"; exit 1; }
	.text/bin/python image_profiles.py "$(PROFILE)"

.PHONY: benchmark-viewer
benchmark-viewer: ## Measure CPU picking and transform costs on three model sizes
	node pod/benchmark-viewer.js

.PHONY: frames
frames: ## Build eight 177.8 mm torso kits and their armored variants
	.cad/bin/python frame_library.py

.PHONY: slice-frames
slice-frames: ## Slice a generated torso library adaptively with staged U1 Orca (KITS=folder)
	@test -f "$(KITS)/kits.json" || { echo 'Supply KITS=folder from make frames'; exit 1; }
	.cad/bin/python slice_frames.py "$(KITS)"

.PHONY: subframes
subframes: ## Export 100 mm detailed joint drafts and exploded views for all 16 subframes
	.cad/bin/python subframe_library.py
