# Contributing to BCI Motor Control

Thank you for your interest in contributing! This document outlines the process for contributing to this Brain-Computer Interface project.

## 🤝 Ways to Contribute

- **Bug reports** — File an issue with reproduction steps
- **Feature requests** — Propose new BCI paradigms, classifiers, or hardware support
- **Code contributions** — Fix bugs, add tests, improve performance
- **Documentation** — Improve README, add docstrings, write tutorials
- **Hardware testing** — Test with OpenBCI, g.tec, or other EEG hardware

## 🚀 Quick Start for Contributors

```bash
# 1. Fork and clone
git clone https://github.com/YOUR_FORK/BCI_Motor_Control.git
cd BCI_Motor_Control

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dev dependencies
pip install -r requirements-dev.txt
pre-commit install

# 4. Run tests to verify setup
pytest -v

# 5. Create a branch
git checkout -b feat/your-feature-name
```

## 📋 Development Standards

### Code Style
- **Formatter:** `ruff format` (line length 120, double quotes)
- **Linter:** `ruff check` (strict selection)
- **Types:** `mypy --strict` on all new code
- **Pre-commit:** All hooks must pass (`pre-commit run --all-files`)

### Testing
- **Unit tests:** One test file per module in `tests/`
- **Coverage target:** ≥50% (enforced in CI)
- **Hardware tests:** Marked with `@pytest.mark.hardware` — skipped in CI
- **Run locally:** `pytest -v --cov=src --cov-report=term-missing`

### Commits
Use [Conventional Commits](https://www.conventionalcommits.org/):
```
feat: add new CSP feature extractor
fix: handle NaN in PSD computation
docs: update README with OpenBCI setup
test: add synthetic EEG generator
refactor: extract pipeline class from main.py
```

### Pull Requests
1. **Title:** Conventional commit format
2. **Description:** What changed, why, and how to test
3. **Checks:** All CI status checks must pass
4. **Review:** At least one maintainer approval
5. **Squash:** Merge with squash to keep history clean

## 🧪 Adding Tests

```python
# tests/test_feature_extraction.py
import numpy as np
import pytest
from src.feature_extraction import FeatureExtractor

def test_extract_features_shape():
    """Features should have correct shape for given config."""
    config = {
        'eeg': {'sampling_rate': 250, 'channels': ['C3', 'C4']},
        'feature_extraction': {'freq_bands': {'alpha': [8, 13], 'beta': [13, 30]}}
    }
    extractor = FeatureExtractor(config)
    
    # 2 channels, 1 second at 250 Hz
    data = np.random.randn(2, 250)
    features = extractor.extract_features(data)
    
    # 2 channels × 2 bands = 4 features
    assert features.shape == (4,)
```

## 📦 Adding Dependencies

1. Add to `requirements.txt` with pinned version
2. Run `pip-tools compile requirements.in` (if using pip-tools)
3. Update `requirements-dev.txt` if dev-only
4. Run `pip-audit` to check for vulnerabilities
5. Update `pyproject.toml` optional-dependencies if appropriate

## 🐳 Docker Changes

- Test locally: `docker build -t bci-motor-control . && docker run --rm -e SDL_VIDEODRIVER=dummy bci-motor-control --help`
- Multi-stage builds preferred
- Non-root user required
- Healthcheck must pass

## 📚 Documentation

- Update `README.md` for user-facing changes
- Add docstrings to all public functions (Google style)
- Type hints required for all public APIs
- Architecture changes → update Mermaid diagram in README

## 🔒 Security

- Never commit secrets, API keys, or real EEG subject data
- Run `gitleaks detect` before pushing
- Report vulnerabilities privately via [SECURITY.md](SECURITY.md)

## 🏷️ Releases

Maintainers only:
1. Update `CHANGELOG.md`
2. Bump version in `pyproject.toml`
3. Tag: `git tag v0.2.0 && git push origin v0.2.0`
4. GitHub Actions builds and publishes to PyPI (if configured)

## ❓ Questions?

Open a [Discussion](https://github.com/ARtorias742/BCI_Motor_Control/discussions) or file an issue.