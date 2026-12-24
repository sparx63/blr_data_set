# Security Policy

## Reporting a Vulnerability
Please report security issues privately by opening a GitHub Security Advisory on the repository or contacting the maintainers via GitHub (`gititachihub`). Do not open public issues for unpatched vulnerabilities.

## Runtime Security Controls (v2 API & Frontend)
- **Security Headers:** Both the FastAPI backend (`app/server.py`) and the Vercel edge configuration (`frontend/vercel.json`) emit:
  - Strict `Content-Security-Policy` (`script-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`; `/docs` Swagger UI receives a scoped CDN policy limited to Swagger assets)
  - `Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and `Cross-Origin-Resource-Policy` (`cross-origin` for `/api/*` and `/media/*` consumed by the Vercel frontend, `same-origin` for HTML roots)
- **CORS:** Explicit allowlist (`localhost`, Vercel production `https://beyond-the-canopy-frontend-roan.vercel.app`, Render origin, and a regex restricted to `^https://beyond-the-canopy-frontend(-[a-z0-9-]+)?\.vercel\.app$`) with restricted methods (`GET`, `POST`, `OPTIONS`) and explicit headers.
- **Input Validation & Body Limits:**
  - All POST schemas (`ReviewRequest`, `SpeakRequest`, `PipelineRunRequest`, `EventIntervalAnnotation`) enforce `extra="forbid"`, bounded field lengths, regex-validated identifiers (`^[A-Za-z0-9_.:-]{1,128}$`), and control-character/HTML-tag sanitization.
  - Global `10 MB` request body cap (`413 Payload Too Large`), and redacted `500` responses in non-debug mode so stack traces and filesystem paths are never leaked.
- **Rate Limiting:** Sliding-window per-IP rate limiting returns HTTP `429` with `Retry-After` on all `POST` endpoints (`/api/speak`, `/api/observations/*/review`, `/api/analyze`, `/api/pipeline/run`) and media routes (`/api/media/*`, `/media/*`).
- **Media Path Hardening:** `/api/media/{kind}/{name}` and `/media/{kind}/{name}` reject path traversal (`..`, URL-encoded variants, backslashes, null bytes, dotfiles, and symlinks) with `404`, and only serve an explicit extension allowlist from approved media/data directories. Static/media directories run read-only in the container (`python:3.11.11-slim`, non-root `user`).

## Authentication Scope & Optional `REVIEW_TOKEN`
- In hackathon demo mode, observation review actions (`POST /api/observations/{obs_id}/review`) are **unauthenticated public demo actions** backed by an append-only JSONL review store (`outputs/reviews_store.jsonl`) kept strictly separate from immutable AI outputs (`outputs/audit_trail.jsonl`, `outputs/predictions.json`).
- Setting the environment variable `REVIEW_TOKEN=<secret>` enforces bearer/header authentication (`X-Review-Token` or `Authorization: Bearer <token>`, verified with `hmac.compare_digest`) on `POST /api/observations/{obs_id}/review`. By default `REVIEW_TOKEN` is unset for open judging demos.

## Dependency Audit Triage & Accepted Risks
- **Serving Runtime (`requirements.serve.txt`):** Pinned to exact tested versions (`fastapi==0.168.3`, `starlette==1.11.2`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `pandas==2.3.3`, `numpy==2.2.6`, `requests==2.34.2`, `scikit-learn==1.9.1`, `joblib==1.6.0`). Audited via `pip-audit` & `trivy`.
- **Frontend Production Bundle (`npm audit --omit=dev`):** **`0` known vulnerabilities** in runtime dependencies shipped in `frontend/dist`. Remaining `npm audit` findings exist solely inside `devDependencies` (`vitest` / `@vitest/coverage-v8` / `jsdom` major version lines) used during local/CI testing and never shipped in the production static bundle.
- **Offline ML Extraction Stack (`requirements.txt`, not installed in deployed serving image):**
  - `protobuf==3.20.1` is required by offline `birdnet` embedding extraction (`--build-arg INSTALL_ML_MODELS=1` only; NOT installed in Render/Docker serving containers). `pip-audit` reports `6` CVEs on `protobuf==3.20.1`; accepted offline-only extraction risk, isolated from serving runtime.
  - `pillow`, `transformers`, `pytest`, `setuptools` in `requirements.txt` remain offline pipeline/test dependencies and are excluded from `requirements.serve.txt` / Docker runtime (`INSTALL_ML_MODELS=0`).
- **Local Tooling Notes:** `docker` and `hadolint` CLIs are unavailable on the Windows build host; Dockerfile hardening was reviewed statically and verified cleanly in container config.
