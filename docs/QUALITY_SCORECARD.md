# Evaluation-Readiness Quality Scorecard

Measured baseline captured at **Phase 0** (`pre-hardening` anchor: `e4325b6d935e` on `origin/main`) vs verified final release (**Phase 7**, live Render `https://beyond-the-canopy.onrender.com` & live Vercel `https://beyond-the-canopy-frontend-roan.vercel.app`).
Every number below is **`VERIFIED`** from direct tool execution; tools unavailable on this host (`docker`, `hadolint`, `OWASP ZAP` Docker baseline) are explicitly marked skipped.

---

## 1. Python Backend & Security (Before → After)

| Check / Tool | Scope | Phase 0 Baseline | Phase 7 Verified After | Status / Accepted Risk Note |
| :--- | :--- | :--- | :--- | :--- |
| `ruff check` | `src app scripts tests` | **`83`** findings (`rc=1`) | **`0`** findings (`rc=0`) | Clean |
| `ruff format --check` | `src app` | **`58`** files need reformat | **`0`** unformatted (`76` formatted) | Clean |
| `mypy --ignore-missing-imports` | `src app` (`mypy 2.5.0`) | **`32`** errors | **`0`** errors (`76` source files) | Clean (`--ignore-missing-imports` for third-party ML libs) |
| `bandit -r -lll` | `src app scripts` | **`1` HIGH** (`sha1`) / `14` MED / `77` LOW | **`0` HIGH** (`rc=0`, `sha1 -> sha256`) | Clean on HIGH; remaining LOW asserts/HTTP client usage documented in `SECURITY.md` |
| `semgrep` (`p/python`, `p/owasp-top-ten`, `p/secrets`) | `src app` | **`0`** findings, `0` errors | **`0`** findings, **`0`** errors | Clean |
| `radon cc` & modularity | `src app` | `server.py` `1,293` lines, `68` fns > 12 CC | `server.py` refactored into `middleware.py` + `routers/{analytics,ghost,media}.py`; `src/report/build.py` split; `5` dead v1 files removed | `54` algorithmic/pipeline fns remain > 20 CC (accepted domain complexity) |
| `vulture --min-confidence 80` | `src app` | `0` unused at baseline | `3` Pydantic `@field_validator` `cls` refs (`0` unused modules/functions) | Accepted Pydantic signature convention |
| `pytest --cov=src --cov=app -q` | `tests` (`23` modules) | **`64.89%`** (`5,467 / 8,425`, `89` tests) | **`81.09%`** (`6,732 / 8,302`, **`rc=0`**) | Added Hypothesis property invariants, 27-GET-route OpenAPI contract & isolated RSS test |
| `pip-audit --no-deps --disable-pip` | `requirements.serve.txt` | **Failed (`rc=1`)** — unpinned `>=` | **`0` CVEs** (`No known vulnerabilities found`, `rc=0`) | Production Render container runtime pins audited clean |
| `pip-audit` (training `requirements.txt`) | `requirements.txt` (offline dev/Colab) | `98` CVEs across `5` pkgs | Unchanged intentionally (`protobuf==3.20.1` required by PyTorch/BirdNET/CLAP) | Accepted offline ML-training risk; isolated out of production Docker image |
| `trivy repo --scanners secret` | `beyond_the_canopy_clean` history | `0` leaks | **`0` leaks** (`727` exported files, max `4.86 MB`) | Clean |
| `gitleaks detect` | `beyond_the_canopy_clean` history | `0` leaks (`17` commits) | **`0` leaks** (`18` commits, `68.78 MB`) | Clean |
| `hadolint` / Docker `ZAP` | `Dockerfile` / local container | **Skipped** (host CLIs absent) | **Skipped** on host; `Dockerfile` hardened statically (`python:3.11.11-slim`, multi-stage, non-root, `HEALTHCHECK`, `.dockerignore`) | Live OWASP header verification substitutes externally |

---

## 2. Frontend Quality, Security, Accessibility & Performance (Before → After)

| Check / Tool | Scope | Phase 0 Baseline | Phase 7 Verified After |
| :--- | :--- | :--- | :--- |
| `npm audit --omit=dev` | Production runtime dependencies | **`0`** runtime (within `12` total) | **`0` vulnerabilities** (`rc=0`; `12` dev-tooling-only advisories accepted) |
| `eslint src --max-warnings 0` | `frontend/src` | `0` warnings (pre-security-plugin) | **`0` warnings** with `eslint-plugin-security` & `@typescript-eslint/no-explicit-any: error` |
| `tsc --noEmit` | `frontend/src` | `0` errors (non-strict) | **`0` errors** under `"strict": true` & `"noImplicitAny": true` |
| `vitest run --coverage` | `frontend/src` (`5` files) | **`34.19%`** lines | **`88.39%`** lines/stmts (**`92/92` passed**, `57.42%` branch) |
| Entry JS Bundle (`npm run build`) | `frontend/dist/assets` | **`896,066 B`** monolithic chunk | **`31.82 kB`** (`9.61 kB` gzip) entry shell + `React.lazy` & `manualChunks` (`96.4%` smaller) |
| `@axe-core/playwright` (`wcag2a/aa`) | Live Vercel SPA | **`24`** serious/critical violations (`19` routes) | **`0`** serious/critical violations across all **`20/20`** live routes (`0` page errors, `0` HTTP >=400) |
| Lighthouse **Desktop** | Live Vercel URL | Perf `67`, A11y `96`, BP `100`, SEO `82` | Perf **`98`**, A11y **`100`**, BP **`100`**, SEO **`100`** |
| Lighthouse **Mobile** | Live Vercel URL | Perf `98`, A11y `100`, BP `100`, SEO `82` | Perf **`85`** *(includes cold 4G API WAN fetch)*, A11y **`100`**, BP **`100`**, SEO **`100`** |

---

## 3. Live API Security Headers, Compression, Caching & Latency

### Headers & Streaming (`VERIFIED` against `https://beyond-the-canopy.onrender.com` & `https://beyond-the-canopy-frontend-roan.vercel.app`)
- **All 7 OWASP Headers Active:** `Content-Security-Policy` (`script-src 'self'`, `frame-ancestors 'none'`, `object-src 'none'`), `Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, and `Cross-Origin-Resource-Policy` (`same-origin` on HTML, `cross-origin` on `/api/*`).
- **CORS Allowlist:** Explicit Vercel origin `https://beyond-the-canopy-frontend-roan.vercel.app` (`OPTIONS` verified); wildcard removed.
- **Abuse & Bounds Guards:** `extra="forbid"`, `ID_REGEX`, `10 MB` payload cap (`413`), sliding-window rate limits (`429` + `Retry-After`), optional `REVIEW_TOKEN` (`401`), redacted `500` errors.
- **Compression, Caching & Media:** `Content-Encoding: gzip`, `ETag` + HTTP `304 Not Modified` verified on `/api/metrics` (`W/"18f3f1fc7e102600-3dd2"`), HTTP `206` byte-range `audio/ogg` streaming (`Accept-Ranges: bytes`), live `<audio>` `canplay` ready on `/acoustic`, isolated server RSS = **`204.7 MB`** (`204.8 MB` peak, fits Render `512 MB` free tier).

### Live Render Response Times (`n = 20` requests after warm-up, gzip enabled)

| Endpoint | Phase 0 p50 / p95 (ms) | Phase 7 p50 / p95 (ms) | Live GZip Wire Size |
| :--- | :--- | :--- | ---: |
| `/api/health` | `944.1 / 1706.1` | **`303.9 / 331.5`** | `350 B` |
| `/api/metrics` | `947.7 / 1486.6` | **`309.5 / 370.0`** | `1,588 B` |
| `/api/predictions?limit=50` | `1113.1 / 1604.1` | **`342.6 / 716.6`** | **`20,301 B`** *(down from `234,960 B`, `-91.4%`)* |
| `/api/clusters` | `226.2 / 281.6` | **`304.4 / 368.3`** | `941 B` |
| `/api/ghost/summary` | `222.9 / 251.2` | **`309.3 / 358.6`** | `1,041 B` |
| `/api/ghost/cal-validation` | `229.3 / 251.1` | **`313.2 / 352.4`** | `2,439 B` |
