# Contributing to Beyond the Canopy

## Local Setup (Python 3.11 + Node 20)
```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.serve.txt
pip install pytest pytest-cov hypothesis ruff mypy

cd frontend
npm ci
```

## Development Workflow
1. Branch from `v2` (do not commit directly to `master`).
2. Keep all thresholds, paths, and feature flags inside `configs/default.yaml` rather than hardcoding values.
3. Preserve frozen zero-leakage evaluation splits: never tune thresholds, priors, or prototypes on `test_known`, `test_unknown`, `test_noise`, or Ghost `BLIND` sites.
4. Keep `PROXY`, `SIMULATED`, `low-n`, and unconfirmed discovery terminology explicit everywhere.

## Required Checks Before Opening a PR
```powershell
.\.venv\Scripts\python.exe -m ruff check src app scripts tests
.\.venv\Scripts\python.exe -m ruff format --check src app scripts tests
.\.venv\Scripts\python.exe -m mypy --no-error-summary
.\.venv\Scripts\python.exe -m pytest tests --cov=src --cov=app -q
.\.venv\Scripts\python.exe -m scripts.check_claims
cd frontend ; npx eslint src --max-warnings 0 ; npx tsc --noEmit ; npx vitest run --coverage ; npm run build
```

## Secrets & Pre-Commit
Never commit `.env`, API tokens (`ADAPTION_API_KEY`, `HF_TOKEN`, `ELEVENLABS_API_KEY`, `XENO_CANTO_API_KEY`), model weights, or raw downloaded archives. Enable `.pre-commit-config.yaml` hooks with `pre-commit install` so `gitleaks` and `ruff` run automatically on staged commits.
