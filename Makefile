.PHONY: run check test lint eval agent-eval dashboard

run:
	uv run supply-planning --refresh

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

test:
	uv run pytest -q

check: lint test

eval:
	uv run supply-planning-eval --domain all

agent-eval:
	uv run supply-planning-agent-eval

dashboard:
	uv run --group dashboard streamlit run dashboard/app.py
