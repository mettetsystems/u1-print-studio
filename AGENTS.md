# Project workflow

Use GNU Make as the default interface for setup, launch, tests and MCP registration. Run `make help` for the current commands. Keep `make setup` and `make run` CPU-only. Use `make test` for local verification. Run `make test-mcp` when checking CAD tool integration.

For new recurring workflows, add a documented Make target, update the README and use the Make command in user-facing instructions. Keep MCP registration and GPU downloads explicit.
