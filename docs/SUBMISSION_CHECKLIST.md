# Beyond the Canopy — Final Submission Checklist

## Canonical Links & Tags
- **Public repo (`master`):** `https://github.com/sparx63/blr_data_set`
- **Live Dashboard (Vercel Vite SPA):** `https://beyond-the-canopy-frontend.vercel.app`
- **Submission PDF:** `https://drive.google.com/file/d/1yyf85c8bz4FkfC8ZQX-JSf6whO-cCPBM/view?usp=sharing`
- **Demo video:** `https://drive.google.com/file/d/1bGqY-ajlCQOyK5UVTTWJNGJLM8TaZvfr/view?usp=sharing`
- **Live API & Root Explorer (Render Docker, PORT `7860`):** `https://beyond-the-canopy.onrender.com`
  - Interactive Swagger Docs: `https://beyond-the-canopy.onrender.com/docs`
  - Live Health Check: `https://beyond-the-canopy.onrender.com/api/health`
  - Automated Investigation Report: `https://beyond-the-canopy.onrender.com/api/report?format=html`
- **Dashboard Config (`frontend/` -> Vercel):**
  - `frontend/vercel.json` specifies `framework: vite`, `outputDirectory: dist`, and SPA rewrites to `/index.html`.
  - Default API env: `VITE_API_BASE=https://beyond-the-canopy.onrender.com`.
  - Linked back from Render via `server.dashboard_url` (`configs/default.yaml`) / `DASHBOARD_URL` env var -> `"Open the dashboard"` link on `https://beyond-the-canopy.onrender.com/`.
- **Git Tags on Clean Repo:** `frontend-ready`, `frontend-v1`, `submission-v1`, `submission-v2`, `submission-final`, `pre-hardening`, `submission-final-2` (development branch `v2` in `blr_data_set`; `master` untouched).

## Key Documentation
- Technical Writeup: `docs/WRITEUP.md`
- Evaluation-Readiness Scorecard, Traceability & Toolchain: `docs/QUALITY_SCORECARD.md`, `docs/TRACEABILITY.md`, `docs/TOOLS_USED.md`, `docs/EVALUATION_CRITERIA.md`, `docs/THREAT_MODEL.md`
- Live Walkthrough & 60s Backup: `docs/DEMO_SCRIPT.md`
- API Contract & OpenAPI Schema: `docs/API_CONTRACT.md`, `docs/openapi.json`
- Frontend Architecture & Contract Gaps: `docs/FRONTEND_README.md`
- Ghost Population Equations & Assumptions: `docs/GHOST_POPULATION.md`
- Adaption AI Live Quality Proof: `docs/ADAPTION.md`, `docs/ADAPTION_DEMO.md`

## Pre-Judging Operational Steps (15 Minutes Before Pitch)
1. **Wake Render Free-Tier API:** Run `python -m scripts.warm_api --url https://beyond-the-canopy.onrender.com --once` (or visit `/api/health`) so cold-start (`~30–50 s`) completes before judges arrive. Keep `scripts/warm_api.py --interval-s 600` running during judging.
2. **Smoke Check All Endpoints:** Run `python -m scripts.smoke_deploy --url https://beyond-the-canopy.onrender.com` and verify `git_commit` matches `origin/main` `HEAD`.
3. **Backup Local API (if venue Wi-Fi drops):** Run `uvicorn app.server:app --host 0.0.0.0 --port 7860` and switch the Frontend TopBar toggle from `Render` to `Local (:8000)` (or launch `http://127.0.0.1:7860/`).
4. **Open Pre-Loaded Browser Tabs:**
   - Tab 1: Dashboard `/` (Overview)
   - Tab 2: Dashboard `/recognition` with `AUD_1-15689-A-4` ready
   - Tab 3: Dashboard `/ghost/cal-validation` & `/ghost/optimizer`
   - Tab 4: Adaption evidence in `docs/adaption/EVIDENCE.md` (live Mithul dashboard; do not treat usage-log IDs as shown on that account)
