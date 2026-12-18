# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Production-grade infrastructure (Phase 1 baseline)
  - Validated configuration with `pydantic-settings` (`config.py`, `config/config.yaml`, `.env.example`)
  - Comprehensive `.gitignore` for models, data, venv, cache
  - Linting/formatting with `ruff` + pre-commit hooks
  - Type checking with `mypy --strict`
  - Security scanning: `bandit`, `pip-audit`, `gitleaks`
  - GitHub Actions CI pipeline (lint, type, security, test, build, docker)
  - Multi-stage Dockerfile (non-root, healthcheck, pinned base)
  - GPL-3.0 license, CONTRIBUTING.md, SECURITY.md, CHANGELOG.md
  - Project structure: `pyproject.toml`, optional dependencies (hardware, dvc, tracking)
- Comprehensive test suite with coverage gates
- Benchmark suite
- Documentation: README, BENCHMARKS.md (to be created), OWASP.md (to be created), CONTRIBUTING.md, SECURITY.md

### Changed
- Refactored configuration to `pydantic-settings` with env overrides
- Extracted configuration to `config.py` with `pydantic-settings`
- Added validated config with `config/config.yaml` and `.env.example`
- Optional dependencies for hardware, DVC, tracking

### Fixed
- Removed hardcoded model paths
- Added auto-creation of `models/` directory
- Fixed random seed for reproducibility

## [0.1.0] — 2026-12-16

### Added
- Initial BCI motor control prototype
- EEG acquisition (simulated + OpenBCI support)
- Preprocessing (bandpass + notch filtering via MNE)
- Feature extraction (PSD via MNE Welch)
- SVM classification (scikit-learn)
- Pygame cursor visualization
- Model training script with simulated data
- Core dependencies: MNE, scikit-learn, pygame, NumPy, SciPy
- Basic unittest tests for classifier and preprocessor
- Basic README with setup instructions

### Known Issues
- No tests for main pipeline
- No CI/CD
- Hardcoded model paths
- No configuration management
- No type hints
- No linting/formatting
- No security scanning
- No containerization
- No license

---

## Release Template

## [X.Y.Z] — YYYY-MM-DD

### Added
- New features

### Changed
- Changes in existing functionality

### Deprecated
- Soon-to-be removed features

### Removed
- Removed features

### Fixed
- Bug fixes

### Security
- Vulnerability fixes

## [1.0.0] — production baseline

### Added
- Production-grade baseline: CI, tests, docs, licensing, and containerization.
