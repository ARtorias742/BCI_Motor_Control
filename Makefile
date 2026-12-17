# BCI Motor Control — Makefile
# Usage: make <target>

.PHONY: help install test lint format type-check security build docker clean

help:
	@echo "BCI Motor Control - Development Commands"
	@echo ""
	@echo "Setup:"
	@echo "  install        Install production dependencies"
	@echo "  install-dev    Install development dependencies"
	@echo "  pre-commit     Install pre-commit hooks"
	@echo ""
	@echo "Quality:"
	@echo "  lint           Run ruff linter"
	@echo "  format         Run ruff formatter"
	@echo "  type-check     Run mypy type checker"
	@echo "  security       Run security scans (bandit, pip-audit, gitleaks)"
	@echo "  check-all      Run all quality checks"
	@echo ""
	@echo "Testing:"
	@echo "  test           Run pytest with coverage"
	@echo "  test-headless  Run tests in headless mode"
	@echo ""
	@echo "Build:"
	@echo "  build          Build wheel and sdist"
	@echo "  docker         Build Docker image"
	@echo "  docker-test    Test Docker container"
	@echo ""
	@echo "Run:"
	@echo "  run            Run BCI (headless)"
	@echo "  train          Train model"
	@echo ""
	@echo "Maintenance:"
	@echo "  clean          Remove build artifacts and cache"
	@echo "  update-deps    Update dependencies to latest compatible versions"

# ─── Setup ────────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt
	pre-commit install

pre-commit:
	pre-commit install

# ─── Quality ──────────────────────────────────────────────────────────────
lint:
	ruff check .

format:
	ruff format .

type-check:
	mypy .

security:
	bandit -r src -x tests,.venv,build,dist,models
	pip-audit -r requirements.txt
	gitleaks detect --source . --verbose

check-all: lint type-check security test

# ─── Testing ──────────────────────────────────────────────────────────────
test:
	python -m pytest -v --cov=src --cov-report=term-missing

test-headless:
	SDL_VIDEODRIVER=dummy HEADLESS=true python -m pytest -v --cov=src --cov-report=term-missing

# ─── Build ────────────────────────────────────────────────────────────────
build:
	python -m build

docker:
	docker build -t bci-motor-control .

docker-test:
	docker run --rm -e SDL_VIDEODRIVER=dummy -e HEADLESS=true bci-motor-control python -c "import src; print('OK')"

# ─── Run ──────────────────────────────────────────────────────────────────
run:
	SDL_VIDEODRIVER=dummy HEADLESS=true python -m bci_motor_control --headless

train:
	python -m bci_motor_control --train

# ─── Maintenance ──────────────────────────────────────────────────────────
clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml bandit-report.json pip-audit-report.json models/*.pkl
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

update-deps:
	pip install --upgrade pip
	pip install --upgrade -r requirements.txt -r requirements-dev.txt
	pip freeze > requirements.txt