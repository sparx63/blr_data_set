# Performance & Efficiency Benchmark Report — Phase 4

All measurements below are **`VERIFIED`** from local Uvicorn/FastAPI runs, `npm run build`, and Lighthouse on built bundles.

---

## 1. API Optimizations & Local Benchmarks

### Implemented Optimizations
1. **`GZipMiddleware` (`minimum_size=500`):** Compresses JSON and HTML payloads above 500 bytes inside the FastAPI app itself (independent of upstream CDN proxies).
2. **`ETag` (`W/"<mtime_ns>-<size>"`) & Conditional `304 Not Modified`:** Zero-overhead backing-file `ETag` validation + `Cache-Control: public, max-age=60, stale-while-revalidate=300` on read-only precomputed endpoints (`/api/metrics`, `/api/clusters`, `/api/ghost/*`, `/api/before-after`, `/api/unknown-proof`, `/api/xc-openset`, `/api/twist-u1`, `/api/registry`, `/api/media/attribution`), while mutable review/health routes keep `Cache-Control: no-cache`.
3. **Mtime-Keyed `_JSON_CACHE` & Precomputed Proxy Metadata:** Eliminates repeated JSON disk parses and `543`-item `deep=True` Pydantic copies per request (`_load_predictions()` now returns lightweight shallow `model_copy(deep=False)` with pre-resolved proxy site labels).
4. **Cached `_resolve_git_commit()`:** Eliminates spawning a `git rev-parse` subprocess on every `/api/health` request (`242.3 ms` -> **`15.0 ms`**).

### Measured Latencies (`n = 20` requests after warm-up, local API)

| Endpoint | Local Before Opt (p50 / p95) | Local After Opt (p50 / p95) | Decoded Payload | `GZip` / `304` Support |
| :--- | :--- | :--- | ---: | :--- |
| `/api/health` | `242.3 ms` / `375.3 ms` | **`15.0 ms`** / **`16.5 ms`** | `562 B` | `gzip` on, `no-cache` |
| `/api/metrics` | `153.2 ms` / `252.8 ms` | **`10.9 ms`** / **`12.9 ms`** | `7,428 B` | `gzip` on, `ETag` + **`304`** |
| `/api/predictions?limit=50` | `155.0 ms` / `244.8 ms` | **`17.8 ms`** / **`21.3 ms`** | `234,960 B` | `gzip` on, `no-cache` |
| `/api/clusters` | `6.9 ms` / `9.0 ms` | **`6.7 ms`** / **`7.7 ms`** | `3,926 B` | `gzip` on, `ETag` + **`304`** |
| `/api/ghost/summary` | `7.2 ms` / `9.0 ms` | **`7.5 ms`** / **`8.3 ms`** | `2,062 B` | `gzip` on, `ETag` + **`304`** |
| `/api/ghost/cal-validation` | `8.5 ms` / `9.8 ms` | **`7.8 ms`** / **`9.8 ms`** | `7,219 B` | `gzip` on, `ETag` + **`304`** |

### Memory Budget & Pipeline Cache-Hit Speed
- **Loaded FastAPI Process Working Set (`WorkingSetSize` after serving predictions & Ghost outputs):** **`203.8 MB`** (`< 300 MB` target; fits cleanly inside Render's `512 MB` free tier).
- **Audio `.npz` Cache-Hit Latency (`embed_audio_observation` on demo clip):** **`7.87 ms`** (`cache_hit=True`), avoiding multi-second ONNX/CLAP re-extraction on unchanged content hashes.

---

## 2. Frontend Bundle Splitting, Lazy Media & Lighthouse

### Bundle Reduction (`npm run build`)
- **Before (Phase 0):** Single monolithic entry JS **`896,066 B`** (`896.1 kB`, `~252 kB` gzip).
- **After (Phase 4 `React.lazy` routes + Vite `manualChunks`):**
  - Initial shell entry chunk (`index-*.js`): **`31.06 kB`** (**`9.43 kB` gzip** — **`96.5%` smaller initial script**)
  - Isolated vendor chunks: `vendor-query` (`41.22 kB`), `vendor-motion` (`114.38 kB`), `vendor-react` (`209.94 kB`), `vendor-charts` (`363.10 kB`, loaded only on chart routes)
  - Route chunks: `7.6 – 16.1 kB` per screen (`2.3 – 4.5 kB` gzip)
- **Media & SEO Hygiene:** Added `loading="lazy" decoding="async"` on spectrogram/camera `<img>` elements (`ObservationDrawer.tsx`, `CameraTrapsPage.tsx`, `AcousticLabPage.tsx`), `<meta name="description">`, `<meta name="theme-color">`, `public/favicon.svg`, and `public/robots.txt`.

### Lighthouse Scores (`vite preview` localhost build -> Render API)

| Profile | Performance | Accessibility | Best Practices | SEO |
| :--- | ---: | ---: | ---: | ---: |
| **Mobile** (Baseline live -> Phase 4 local preview) | `98` -> **`91`** *(network wait on live Render)* | `100` -> **`100`** | `100` -> **`96`** | `82` -> **`100`** |
| **Desktop** (Baseline live -> Phase 4 local preview) | `67` -> **`73`** *(+6 pts)* | `96` -> **`100`** | `100` -> **`96`** | `82` -> **`100`** |

> *Note:* Local `vite preview` still fetched initial API JSON over the WAN from `https://beyond-the-canopy.onrender.com` before the Render backend redeploy (Phase 7), which adds ~`0.9 s` API wait to Desktop LCP. Accessibility (**`100`**) and SEO (**`100`**) both reached **`100`** on Mobile and Desktop.
