PORT ?= 8000

.PHONY: help demo format check
help: # Show available commands
	@grep -E '^[a-zA-Z-]+:.*#' Makefile

demo: # Install dependencies, free PORT, start the demo, and open the browser
	@lsof -tiTCP:$(PORT) -sTCP:LISTEN | xargs kill -9 2>/dev/null || true
	PORT=$(PORT) uv run --locked --no-dev demo.py

format: # Format Python code
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

check: # Check lockfile, Python, and formatting
	uv lock --check
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked ty check .
