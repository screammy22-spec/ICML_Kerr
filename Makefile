.PHONY: install check lint format test verify-results report

install:
	uv sync --extra dev --frozen

lint:
	uv run ruff check src/qnm_ringdown tests

format:
	uv run ruff format src/qnm_ringdown tests

test:
	uv run pytest

check: lint test

verify-results:
	uv run qnm-ringdown verify-results

report:
	$(MAKE) -C report/src
