# Contributing to Handson-ml3-Notes

Thank you for helping keep these study notes accurate and easy to navigate.

---

## Development Setup
1. Install Python `3.14` (see `.python-version`; tooling and CI support Python `3.11`–`3.14`).
2. Create a virtual environment and install the notebook tooling and dev checks:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/pre-commit install --hook-type pre-commit --hook-type commit-msg
```

To execute the TensorFlow and Keras notebooks locally, install the `notebooks` extra in a TensorFlow-compatible environment (or open any chapter directly in Google Colab from [README.md](README.md)).

---

## Notebook & Code Verification
- Keep notebook execution counts ordered sequentially with `.venv/bin/homl-tools sort-counts notebooks/<chapter>.ipynb`.
- Verify all notebooks parse cleanly and every referenced local image exists under `images/`:

```bash
.venv/bin/homl-tools validate notebooks
.venv/bin/pre-commit run --all-files
.venv/bin/mypy src/handson_ml3_notes utils
.venv/bin/pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget
```
