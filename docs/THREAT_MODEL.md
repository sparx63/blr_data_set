# Threat Model (STRIDE) — Beyond the Canopy v2

## System Trust Boundaries
1. **Untrusted Data Ingestion (`data/`, CSV/JSON/audio/images/video):** Local batch pipeline parses potentially malformed filenames, corrupted media, EXIF/text metadata, and unverified habitat/site tables.
2. **Public Edge & SPA (`https://beyond-the-canopy-frontend-roan.vercel.app`):** Browser-rendered React + TypeScript UI over HTTPS.
3. **Public FastAPI Backend (`https://beyond-the-canopy.onrender.com`):** Serves precomputed JSON outputs, curated media bundle (`<= 40 MB`), optional TTS narration (`/api/speak`), optional live inference (`/api/analyze`), and human review appends (`/api/observations/*/review`).
4. **External Optional APIs:** Adaption AI (`ADAPTION_API_KEY`), Xeno-canto (`XENO_CANTO_API_KEY`), ElevenLabs (`ELEVENLABS_API_KEY`) — stored only in `.env` / Render environment variables, never in git.

---

## STRIDE Analysis & Mitigations

| Category | Asset / Flow | Threat Scenario | Existing / Hardened Mitigation | Residual Risk |
| :--- | :--- | :--- | :--- | :--- |
| **S — Spoofing** | Human Review endpoint (`POST /api/observations/{obs_id}/review`) | Unauthenticated visitor posts fake species confirmations or spoofed reviewer identity | Intentional unauthenticated demo mode documented in `SECURITY.md`; reviewer text sanitized & tagged separately from AI output (`ai_output_mutated: false`); optional `REVIEW_TOKEN` (`hmac.compare_digest`) locks writes when set | Low (in open demo mode without `REVIEW_TOKEN`, reviews reset on ephemeral restart & never alter AI ground outputs) |
| **T — Tampering** | Immutable AI Predictions & Audit Trail (`outputs/predictions.json`, `audit_trail.jsonl`) | Client mutates AI predictions, injects fake `cluster_id` or injects prompt/HTML text into `/api/speak` | AI predictions loaded as deep copies (`review_status` merged per request); `SpeakRequest` completely ignores client `text` and speaks only capped server explanations; `extra="forbid"` + HTML tag stripping on all POST models | Very Low |
| **T — Tampering** | Static / Curated Media (`/api/media/{kind}/{name}`) | Path traversal (`../`, `%2e%2e`, backslashes, symlinks, null bytes) reading `.env` or server files | Strict `_validate_media_request` + symlink/base containment `_is_safe_regular_file` returning `404`; extension allowlist; container `chmod go-w,u-w` on code & `media/` | Very Low |
| **R — Repudiation** | Human reviews & Adaption runs | Unattributed edits or silent external API usage | Append-only `reviews_store.jsonl` with `review_id`, `timestamp`, `ai_state_snapshot`, `reviewer`; `adaption_usage_log.jsonl` records every API call; thread-safe `_STORE_LOCK` | Low |
| **I — Information Disclosure** | Errors, Secrets, Ghost BLIND Split | Unhandled exception leaks local Windows/Linux paths or stack traces; API keys leaked in git/logs; BLIND truth leakage | Global production error handler returns opaque `error_id` without traceback; `trivy` + `gitleaks` (`0` secrets across clean repo git history); `frozen_params.json` SHA-256 enforces CAL-only fitting (`assert_no_blind_ids`) | Very Low |
| **I — Information Disclosure** | Cross-origin script/XSS | Reflected/stored XSS via reviewer notes steals tokens or renders arbitrary DOM | CSP (`script-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`), React automatic escaping, server HTML/control-char sanitizer, `X-Content-Type-Options: nosniff` | Very Low |
| **D — Denial of Service** | Upload / TTS / Review / Media flood | Large payload upload (>10 MB), rapid ElevenLabs credit drain via `/api/speak`, or review/media spam | `10 MB` request body limit middleware (`413`), sliding-window IP rate limits on all `POST` & media routes returning `429` + `Retry-After`, `/api/speak` capped at `500` chars & cached per `obs_id` | Medium (in-memory rate limit resets across worker restarts; Render free tier is single-instance) |
| **E — Elevation of Privilege** | Container / Dependency execution | Container breakout or RCE via unsafe upload/ML model checkpoint | Multi-stage `python:3.11.11-slim` running as non-root `user` (UID 1000); `ENABLE_LIVE_ANALYZE=0` & `ENABLE_PIPELINE_RUN=0` in production; `requirements.serve.txt` excludes heavy ML pickle/checkpoint frameworks | Very Low |
