# Deployment Guide — Hugging Face Spaces (Docker CPU Basic)

## Verified Free-Tier Limits (`[VERIFIED]` `2026-12-20`)
- **Hardware:** `cpu-basic` (**2 vCPU**, **16 GB RAM**, **50 GB ephemeral disk**, **$0/hr**)
- **Port:** Container must listen on **port `7860`** (`ENV PORT=7860`, `--port ${PORT:-7860}`).
- **Storage note:** Container filesystem is ephemeral and resets on Space sleep (~48h inactivity). All precomputed API JSONs/CSVs (`outputs/`), demo data (`data/demo_pack/`), and curated media (`media/`, `<= 40 MB`) are committed cleanly in the clean export repository.
- **Weight strategy:** Default image uses `requirements.serve.txt` + `ENABLE_LIVE_ANALYZE=0` so it builds quickly and boots under `<250 MB` RAM; `/api/analyze` cleanly returns `{"available": false, "status": "not available in this deployment"}` instead of crashing. Pass `--build-arg INSTALL_ML_MODELS=1` and set Space Variable `ENABLE_LIVE_ANALYZE=1` to install ML dependencies and enable live single-file inference.

---

## Minimal Manual Deployment Steps (Hugging Face Spaces)
1. Go to **huggingface.co/new-space**:
   - **Space name:** `beyond-the-canopy-api` (or any name)
   - **License:** MIT
   - **Space SDK:** **Docker** (`Blank`)
   - **Hardware:** **CPU basic · 2 vCPU · 16 GB · FREE**
2. Push the exported clean repo (`beyond_the_canopy_clean/`) to the Space remote:
   ```bash
   git remote add space https://huggingface.co/spaces/<HF_USERNAME>/<SPACE_NAME>
   git push space main
   ```
3. *(Optional)* In **Space Settings -> Variables & secrets**:
   - Only add `ELEVENLABS_API_KEY` if you set `integrations.elevenlabs.enabled: true` in `configs/default.yaml`.
   - Leave `ADAPTION_API_KEY` unset for zero-cost offline mode, or add your Adaption free-tier key if running live audits.
   - To enable live uploads on `/api/analyze`, set Space Variable `ENABLE_LIVE_ANALYZE=1` (requires `INSTALL_ML_MODELS=1` during Docker build and sufficient RAM for CLAP + BioCLIP 2).
4. Once status becomes **Running**, verify every endpoint cleanly:
   ```bash
   python -m scripts.smoke_deploy --url https://<HF_USERNAME>-<SPACE_NAME>.hf.space
   ```

## Local Container & API Run
```bash
# Build & run locally (if Docker Desktop/Engine is installed)
docker build -t beyond-canopy-v2 .
docker run --rm -p 7860:7860 beyond-canopy-v2

# Or run directly via Python venv on port 7860
uvicorn app.server:app --host 0.0.0.0 --port 7860
python -m scripts.smoke_deploy --url http://127.0.0.1:7860
```

---

## Live Deployment Attempt Log (`2026-12-20`)
- **GitHub (`origin`):** Published cleanly at **https://github.com/gititachihub/beyond-the-canopy** (`main` branch, `482` files, `max_file_mb=4.48 MB`, `0` secrets).
- **Hugging Face Spaces (`renzzz123/beyond-the-canopy`):** `HfApi().create_repo(..., space_sdk="docker", space_hardware="cpu-basic")` returned **`402 Payment Required`**:
  > *"Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription."*
- **Action:** Stopped cleanly per zero-billing rules without upgrading. Alternative free hosts for the FastAPI Docker container (`Dockerfile`, port `7860`) include Render Free Web Service, Railway Free Trial, or running locally via `uvicorn app.server:app --host 0.0.0.0 --port 7860` (passed `scripts/smoke_deploy.py` cleanly).

---

## Render Free-Tier Docker Deployment
- **Config:** [render.yaml](render.yaml) (`runtime: docker`, `plan: free`, `healthCheckPath: /api/health`, `PORT` auto-injected by Render, defaults to `7860` when unset).
- **Deploy Steps:**
  1. In Render Dashboard -> **New +** -> **Blueprint** (or **Web Service**), connect `https://github.com/gititachihub/beyond-the-canopy`.
  2. Render reads `render.yaml` + `Dockerfile` automatically (512 MB RAM free tier; `ENABLE_LIVE_ANALYZE=0` default keeps peak RSS well under 400 MB).
  3. **Free-tier caveat (sleep & ephemeral disk):** Render free web services spin down after ~15 minutes of inactivity (first cold request takes ~30–50 s), AND the container filesystem is **ephemeral** — any human review actions recorded at runtime (`outputs/reviews_store.jsonl`) reset when the container restarts or redeploys. Use **`GET /api/reviews/export`** (`?format=json|jsonl|csv`) to download and back up human reviews locally.
  4. Verify live deployment:
     ```bash
     python -m scripts.smoke_deploy --url https://beyond-the-canopy.onrender.com
     ```
## Keep-Alive & Demo-Day Local Fallback
- **Keep-Alive Utility (`scripts/warm_api.py`):** Prevent Render free-tier sleep right before or during a live demo by pinging `/api/health` every 10 minutes:
  ```bash
  python -m scripts.warm_api --url https://beyond-the-canopy.onrender.com --interval-s 600
  # Or single pre-demo wake-up check (65s timeout for Render cold start):
  python -m scripts.warm_api --url https://beyond-the-canopy.onrender.com --once
  ```
- **Local Demo-Day Fallback (zero network / instant response):**
  ```bash
  uvicorn app.server:app --host 0.0.0.0 --port 7860
  python -m scripts.smoke_deploy --url http://127.0.0.1:7860
  ```
- **Latest Verified Deployment (`2026-12-23`, updated after Vercel & Release Prep):**
  - **Frontend Dashboard URL (Vercel):** `https://beyond-the-canopy-frontend-roan.vercel.app`
  - **Backend API URL (Render):** `https://beyond-the-canopy.onrender.com` (linked to Vercel via `server.dashboard_url` / `DASHBOARD_URL`)
  - **Health (`200 OK`):** See live `git_commit` and `data_run_id` returned by `GET /api/health` (clean repo export `main` synced from branch `v2`, `543` records, `mock_mode=false`, `206.49 MB` measured local RSS <= 400 MB limit).
  - **Smoke Test (`python -m scripts.smoke_deploy --url https://beyond-the-canopy.onrender.com`):** Run after every push to `origin/main`.
