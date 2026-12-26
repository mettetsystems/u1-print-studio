.DEFAULT_GOAL := help
export U1_PORT ?= 47831
export ORCA_BIN
.PHONY: help setup run setup-gpu run-gpu setup-image setup-text test test-ui test-cad test-gpu test-mcp register-cad register-gpu register-freecad register-blender register-orca mcp-list

help: ## List project commands
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-18s %s\n", $$1, $$2}' Makefile

setup: ## Install CPU-only CAD tools
	bash desktop.sh setup-cad

run: ## Start CPU-only studio (override with U1_PORT=47832)
	bash desktop.sh cad

setup-gpu: ## Install full desktop stack including CAD and GPU models
	bash desktop.sh setup

run-gpu: ## Start GPU studio
	bash desktop.sh studio

setup-image: ## Install only the GPU image-to-3D environment
	bash setup.sh

setup-text: ## Install only the text-to-image environment
	bash setup-text.sh

test: test-ui test-cad ## Run local tests with Node and CadQuery

test-ui: ## Test viewer and parts planner
	node viewer.test.js
	node sheet.test.js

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
