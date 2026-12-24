# Changelog

## [2.2.0] - 2026-12-23 — Evaluation-Readiness & Hardening Pass
### Security
- Enforced OWASP security headers middleware (`CSP`, `HSTS`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `CORP`) on Render API and Vercel edge config (`frontend/vercel.json`).
- Narrowed CORS allowlist & project-only Vercel preview regex, restricted methods/headers, added `10 MB` payload cap (`413`), sliding-window POST/media rate limiting (`429` + `Retry-After`), optional `REVIEW_TOKEN`, redacted production 500 error responses, strict `extra="forbid"` + HTML sanitization on POST schemas, pinned `requirements.serve.txt` (`0` CVEs via `pip-audit`), and hardened multi-stage non-root `Dockerfile`.
- Added `SECURITY.md`, `docs/THREAT_MODEL.md`, and `.pre-commit-config.yaml`.

### Quality, Testing & Accessibility
- Refactored `app/server.py` into `app/middleware.py` and `app/routers/{analytics,ghost,media}.py`, extracted report helpers in `src/report/build.py`, and fixed `cluster.py:347` (`matched_card`).
- Achieved `0` ruff lint/format errors, `0` mypy errors across `src/` & `app/`, and `0` ESLint (`eslint-plugin-security`) / strict `tsc` warnings.
- Added Hypothesis property tests, OpenAPI schema contract conformance, Vitest component/page suites, and Playwright E2E + `@axe-core/playwright` (`81.04%` pytest-cov, `88.29%` Vitest coverage, `0` serious/critical Axe violations across 19 routes).

### Performance & Engineering Practice
- Added `GZipMiddleware`, O(1) `ETag`/`304 Not Modified`, mtime-keyed JSON caching, cached `_resolve_git_commit()`, Vite `manualChunks` + `React.lazy` routes, SEO metadata, and lazy image loading (`docs/PERFORMANCE.md`).
- Added GitHub Actions CI + CodeQL workflows, `dependabot.yml`, `CODEOWNERS`, templates, `CONTRIBUTING.md`, `ATTRIBUTION.md`, `CITATION.cff`, and ADRs (`docs/adr/`).

## [2.1.0] - 2026-12-22 — Mission 02 Twist & Ghost Population Platform
- Delivered Stage 2–6 open-set multimodal discovery pipeline, Twist R2/S/U1 incremental pattern promotion & reassessment, timed acoustic events, evidence-aware fusion, immutable audit trail + separate human review queue, curated `<=40 MB` media bundle, Ghost Population Bayesian occupancy + MILP planner, and the 19-route React + TypeScript dashboard.
