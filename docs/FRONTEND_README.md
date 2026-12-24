# Beyond the Canopy — Frontend v1 (`frontend/`)

Obsidian-styled (`#0A0A0A` canvas, `#121212` surface panels, `1px` `#242424` hairline borders, `#FFD400` single accent) React + TypeScript dashboard covering all 19 routes across Discovery, Adaptation/Wildlife Open-Set, Human Review Governance, and Ghost Population occupancy modelling.

## Quick Start

```bash
cd frontend
cp .env.example .env        # optional; defaults to https://beyond-the-canopy.onrender.com
npm install
npm run gen:api             # regenerate src/api/schema.d.ts from ../docs/openapi.json
npm run dev                 # start local Vite server on http://localhost:5173
```

## Build, Lint & Test

```bash
npm test                    # Vitest: 61 tests across API client + all 19 screens (loading/empty/error)
npm run lint                # ESLint (0 errors, 0 warnings)
npm run typecheck           # tsc --noEmit
npm run build               # tsc --noEmit && vite build -> dist/
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `VITE_API_BASE` | `https://beyond-the-canopy.onrender.com` | Primary FastAPI backend base URL (topbar includes a runtime Render / `http://127.0.0.1:8000` local fallback switcher). |

Render free-tier instances sleep after inactivity (~30–60 s cold start). `wakeHealthCheck(60000)` in `src/api/client.ts` polls `/api/health` for up to `60 s` while displaying a live wake indicator before falling through to an explicit error card showing the failing URL and HTTP status.

## Architecture: Data Layer vs Visual Layer

### Data Layer (`frontend/src/api/`)
- `schema.d.ts` — Auto-generated directly from `docs/openapi.json` via `openapi-typescript`.
- `types.ts` — Re-exports generated OpenAPI schemas and defines typed interfaces for the untyped JSON routes listed under **Contract Gaps** below.
- `client.ts` — Central `apiRequest` / `wakeHealthCheck` / `resolveMediaUrl` wrapper (`ApiRequestError`, console error logging, 60 s cold-start retry loop). No page or component fetches raw URLs directly.
- `hooks.ts` — TanStack Query hooks (`useHealthQuery`, `usePredictionsQuery`, `useSubmitReviewMutation`, `useGhostSummaryQuery`, etc.).

### Visual Layer (`frontend/src/components/` & `frontend/src/pages/`)
- `components/Layout.tsx` — Responsive sidebar navigation (19 routes) + TopBar (`API OK` status pill, `git_commit`, `data_run_id`, `record_count`, Render/Local toggle, `Waking the server` banner).
- `components/Badges.tsx` — Accessible state pills (`known`, `potential_unknown`, `noise`, `ambiguous`) plus `PROXY`, `SIMULATED`, `CAL`, `BLIND`, `ARTEFACT`, and `low-n, indicative` (`n < 30`) badges.
- `components/QueryBoundary.tsx` — Shared loading skeleton, explicit `{URL, HTTP status}` error banner with retry button, and 0-row empty notice.
- `components/AudioPlayer.tsx` — Dual `<source>` `.ogg` + `.mp3` audio player that hides cleanly as `"audio not included in this deployment"` when an observation is not in the media bundle.
- `components/ObservationDrawer.tsx` — Slide-over inspector with What-If modality drop, TTS explanation playback, 6-metric open-set breakdown, acoustic event intervals, immutable audit history (`ai_output_mutated: false`), and separate Human Review form (`POST /api/observations/{id}/review`).
- `pages/` — 13 core & adaptation views (`OverviewPage`, `RecognitionPage`, `AcousticLabPage`, `CameraTrapsPage`, `DiscoveryPage`, `RegistryPage`, `AdaptationPage`, `WildlifeOpenSetPage`, `EcologyPage`, `InvestigationPage`, `ReviewQueuePage`, `AdaptionUsagePage`, `ReportPage`) plus 6 Ghost Population views under `pages/ghost/` (`GhostOverviewPage`, `GhostCalValidationPage`, `GhostAuditPage`, `GhostTrendsPage`, `GhostSitesPage`, `GhostOptimizerPage`).

## Contract Gaps Found in `docs/openapi.json`

Backend source and `docs/openapi.json` were kept untouched per stage rules; frontend `src/api/types.ts` bridges these gaps strictly on the client:

1. **15 untyped generic `object` response schemas in `docs/openapi.json`:** `GET /api/events`, `GET /api/registry`, `GET /api/before-after`, `GET /api/unknown-proof`, `GET /api/xc-openset`, `GET /api/twist-u1`, `GET /api/adaption`, `GET /api/media/attribution`, `GET /api/media/status/{obs_id}`, `POST /api/analyze`, `GET /api/ghost/summary`, `GET /api/ghost/audit`, `GET /api/ghost/cal-validation`, `GET /api/ghost/optimizer`, and `GET /api/ghost/detection-model` all declare empty JSON `object` schemas instead of typed Pydantic models.
2. **2 endpoints with `null`/omitted OpenAPI response schemas:** `GET /api/report` (returns JSON wrapper `{ available, markdown, html }` when `format=json` or HTML/Markdown otherwise) and `GET /api/reviews/export` (`format=json|csv` download).
3. **Inlined literal types in OpenAPI:** `StateLiteral` and `AudioEventInterval` are inlined inside `ObservationPrediction` / `AudioDetail` in `schema.d.ts` rather than exported as standalone component schemas.
4. **Live JSON key drift vs draft frontend assumptions (observed and resolved against live API payloads):**
   - `/api/unknown-proof` emits `auroc_fused`, `at_fixed_90pct_known_recall.unknown_flag_rate`, and `forced_guess_baseline.unknown_accuracy` rather than flat `auroc` / `unknown_flagged_at_fixed_recall`.
   - `/api/xc-openset` emits flat `auroc`, `auroc_ci95`, `unknown_detection_at_90_known_recall`, `known_false_rejection_rate` scalars inside `runs[]` rather than `{ value, ci95 }` objects.
   - `/api/ghost/summary` emits `brier_score`, `mean_psi`, `trend_class_counts`, and `optimizer_loss_capture_bayes_vs_greedy_naive_random`.
   - `/api/ghost/optimizer` nests pseudo-blind validation metrics under `cal_pseudo_blind_validation.milp_posterior.weighted_loss_capture_share`.
5. **Unwired optional endpoint:** `GET /api/ghost/detection-model` and `POST /api/pipeline/run` are defined in OpenAPI; the 6 Ghost screens render `cal-validation` detection calibration directly and do not trigger heavy synchronous pipeline runs from the browser UI.
