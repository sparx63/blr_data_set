## Summary
Brief summary of the change and affected pipeline/API/frontend modules.

## Verification Checklist
- [ ] `ruff check` and `ruff format --check` pass cleanly
- [ ] `mypy` passes with zero errors
- [ ] `pytest tests -q` passes with no test-split leakage
- [ ] Frontend `eslint --max-warnings 0`, `tsc --noEmit`, `vitest run`, `npm run build` pass
- [ ] `trivy` / `gitleaks` confirm zero exposed secrets
- [ ] Simulated or proxy claims remain accurately labelled
