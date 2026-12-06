.PHONY: test test-full check compile clean lint format all help

PYTHON ?= python
CORE_TEST_ARGS ?= tests

help:
	@echo "make test             - run the CPU test suite"
	@echo "make test-full        - run the full test suite"
	@echo "make lint             - check code with ruff"
	@echo "make format           - auto-format code with ruff"
	@echo "make compile          - syntax-check Python sources with compileall"
	@echo "make check            - run compile checks and the core test suite"
	@echo "make all              - lint + core test"
	@echo "make clean            - remove Python cache files"

test:
	$(PYTHON) -m pytest -q -m "not gpu" $(CORE_TEST_ARGS)

test-full:
	$(PYTHON) -m pytest -q tests

lint:
	$(PYTHON) -m ruff check touchwam/ benchmarks/ scripts/ tests/

format:
	$(PYTHON) -m ruff format touchwam/ benchmarks/ scripts/ tests/
	$(PYTHON) -m ruff check --fix touchwam/ benchmarks/ scripts/ tests/

compile:
	$(PYTHON) -m compileall touchwam benchmarks scripts tests

check: compile test

all: lint test

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	find . -name "*.pyc" -delete
