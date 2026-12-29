.DEFAULT_GOAL := help
export U1_PORT ?= 47831
export ORCA_BIN
.PHONY: help setup run setup-gpu run-gpu setup-image setup-text setup-python setup-partcrafter setup-vllm image pipeline gpu-coord test test-ui test-cad test-gpu test-mcp test-pipeline register-cad register-gpu register-freecad register-blender register-orca mcp-list install discover pod pod-dev pod-build pod-stop test-pod pod-save

help: ## List project commands
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-18s %s\n", $$1, $$2}' Makefile

setup: ## Install CPU-only CAD tools
	bash desktop.sh setup-cad

run: ## Start CPU-only studio (override with U1_PORT=47832)
	bash desktop.sh cad

setup-python: ## Install a user-local Python 3.11 for GPU environments
	bash setup-python.sh

setup-gpu: ## Install full desktop stack including CAD and GPU models
	bash desktop.sh setup

run-gpu: ## Start GPU studio
	bash desktop.sh studio

setup-image: ## Install only the GPU image-to-3D environment
	bash setup.sh

setup-trellis: ## Install TRELLIS.2-4B as a second image-to-3D option
	bash setup-trellis.sh

setup-text: ## Install only the text-to-image environment
	bash setup-text.sh

setup-partcrafter: ## Install PartCrafter and download its local weights
	bash setup-partcrafter.sh

setup-vllm: ## Install vLLM-Omni for the load/unload image endpoint
	bash setup-vllm.sh

image: ## Start the local image endpoint that loads and offloads between tasks
	python3 image_service.py

pipeline: ## Start the local image to 3D to joints pipeline service
	python3 pipeline_service.py

gpu-coord: ## Start the loopback GPU coordinator for Qwen, Flux and PartCrafter
	python3 gpu_coord.py

.PHONY: offline-skill test-skill roxy-plates
roxy-plates: ## Rebuild wide and two-print Orca plates from local Roxy exports
	.cad/bin/python outputs/roxy/plates.py

offline-skill: ## Sync the humanoid guide and rebuild the air-gapped skill bundle
	python3 offline/package_skill.py

test-skill: ## Check the standalone prompt, archive and checksums
	python3 offline/package_skill.py --check

test: test-ui test-cad test-skill test-pod test-pipeline ## Run local tests with Node and CadQuery

test-ui: ## Test viewer and parts planner
	node viewer.test.js
	node sheet.test.js
	node pod/markup.test.js

test-cad: ## Test CPU studio, geometry and STEP exports
	.cad/bin/python -m unittest test_local
	.cad/bin/python cad_tools.py --test

test-gpu: ## Test desktop environment and STL export without inference
	.venv/bin/python -m unittest test_local
	.venv/bin/python pipeline.py --test

test-mcp: ## Generate example parts through local CAD MCP
	.cad/bin/python check_cad_mcp.py

register-cad: ## Register CAD MCP with Codex
	bash register-mcp.sh cad

register-gpu: ## Register GPU reconstruction MCP with Codex
	codex mcp add U1-Print-Studio -- "$$PWD/desktop.sh" mcp

register-freecad: ## Register FreeCAD MCP with Codex
	bash register-mcp.sh freecad

register-blender: ## Register Blender MCP with Codex
	bash register-mcp.sh blender

register-orca: ## Register Orca MCP with ORCA_BIN=/absolute/path/to/orca-slicer-mcp
	bash register-mcp.sh orca "$$ORCA_BIN"

mcp-list: ## List configured Codex MCP servers
	codex mcp list

install: ## Run the install wizard for the skill image, local models and GPU components
	bash pod/install.sh

discover: ## Probe local OpenAI-compatible model endpoints
	python3 pod/discover.py --save

pod: ## Start the disconnected local skill pod
	bash pod/run.sh

pod-dev: ## Start the pod with smaller developer models that fit beside a rebuild
	U1_DEV=1 bash pod/run.sh

pod-build: ## Rebuild the pod image after stopping local GPU models
	bash pod/stop.sh
	-pkill -f 'llama serve' >/dev/null 2>&1 || true
	-pkill -f 'python3 image_service.py' >/dev/null 2>&1 || true
	podman build -t localhost/u1-design-local:offline -f pod/Containerfile .

pod-stop: ## Stop the local skill pod
	bash pod/stop.sh

test-pod: ## Check local discovery, skill packaging and MCP inventory
	python3 pod/test_pod.py

test-pipeline: ## Check GPU assignment and joint proposal without inference
	python3 mini_pipeline.py --test
	python3 -m unittest test_pipeline

pod-save: ## Export the local skill image for an air-gapped copy
	@test -n "$$(command -v podman || command -v docker)" || { echo 'Need Podman or Docker'; exit 1; }
	$$(command -v podman || command -v docker) save -o u1-design-local-offline.tar localhost/u1-design-local:offline

.PHONY: setup-blender blender-script
setup-blender: ## Install isolated Blender 4.5 Python runtime after make setup
	.cad/bin/python -m pip install --target vendor/roxy-blender --upgrade 'bpy==4.5.18' 'numpy<2'

export SCRIPT
blender-script: ## Run a trusted local Blender script with SCRIPT=path/to/file.py
	@test -n "$$SCRIPT" || { echo 'Supply SCRIPT=path/to/file.py'; exit 2; }
	BLENDER_USER_RESOURCES="$$PWD/vendor/roxy-config" PYTHONPATH="$$PWD/vendor/roxy-blender" .cad/bin/python "$$SCRIPT"
