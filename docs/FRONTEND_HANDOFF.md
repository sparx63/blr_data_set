# Frontend Handoff Guide — Beyond the Canopy v2 API

**OpenAPI Spec:** [docs/openapi.json](openapi.json) | **Full Schema Contract:** [docs/API_CONTRACT.md](API_CONTRACT.md)

---

## 1. Base URL, CORS & Cold-Start Behaviour

- **Frontend env variable (configurable, never hardcode):**
  - Vite / React: `VITE_API_BASE_URL=https://beyond-the-canopy.onrender.com`
  - Next.js: `NEXT_PUBLIC_API_BASE_URL=https://beyond-the-canopy.onrender.com`
  - Local dev / demo-day fallback API: `http://127.0.0.1:7860` (`uvicorn app.server:app --host 0.0.0.0 --port 7860`)
  - **Mock server note:** Do **NOT** point the frontend at `app/mock_server.py` (which only contains v2.0 fixture stubs). Always connect to the live API (`app.server:app` locally or the Render URL above) so all v2.1/v2.2 routes (`/api/events`, `/api/review/queue`, `/api/ghost/*`, etc.) are available.
- **CORS pre-configured for:** `http://localhost:5173`, `http://localhost:3000`, `http://127.0.0.1:5173`, `http://127.0.0.1:3000`, `https://beyond-the-canopy.onrender.com`, and `https://*.vercel.app`.
- **Render Free-Tier Cold Start (~30–60 s):**
  - Render's free web service spins down after ~15 minutes of idle traffic.
  - The very first request after sleep takes **~30–60 seconds** to wake up.
  - **UI rule:** Call `GET /api/health` on app mount with an extended timeout (`>= 65000 ms`) or automatic retry + show a polite banner: *"Waking biodiversity API server (Render free tier cold start, ~30–60 s)..."* rather than failing with a timeout error.
- **Ephemeral Review Storage Warning:**
  - Human review actions (`POST /api/observations/{id}/review`) write to Render's ephemeral disk (`outputs/reviews_store.jsonl`) and reset if the container restarts or redeploys. Expose a clear **Export Reviews** button wired to `GET /api/reviews/export?format=json` (or `csv`).

---

## 2. State Names, Colours & Epistemic Wording Rules

### Canonical States & Recommended Badge Palette
| `state` | Meaning | Hex Colour | Tailwind Token Hint |
|---|---|---|---|
| `known` | High confidence & in-distribution (`novelty < threshold - band`), passes bio gate | `#16A34A` (Emerald Green) | `emerald-600` / `bg-emerald-950 text-emerald-300` |
| `potential_unknown` | Novel biological signal (`novelty > threshold + band`) — **candidate acoustic/visual signature only** | `#D97706` (Amber Orange) | `amber-600` / `bg-amber-950 text-amber-300` |
| `ambiguous` | Boundary novelty, low quality, untrusted empty frame, or contradictory same-subject conflict | `#7C3AED` (Violet) | `violet-600` / `bg-violet-950 text-violet-300` |
| `noise` | Non-biological / wind / anthropogenic noise / static empty frame | `#64748B` (Slate Gray) | `slate-500` / `bg-slate-900 text-slate-300` |

### Mandatory Wording & Disclosure Rules
1. **Potential Discoveries Only (NEVER "confirmed species"):**
   - Render `potential_unknown` observations and `UNKNOWN-*` entries as **"Unidentified Acoustic Signature"**, **"Potential Discovery Candidate"**, or **"Awaiting Taxonomic Review"** — never claim a confirmed new species.
2. **Mandatory `SIMULATED` & `PROXY` Badges:**
   - Render a prominent **`SIMULATED`** pill whenever:
     - `obs_id` starts with `PAIR_` or `SIM_`, OR `pair_note` includes `"label join"` / `"conflict"`, OR
     - Any endpoint item carries `"simulated": true` or `"is_simulated": true` (e.g., `simulated_degradation_vs_snr`, `simulated_overlap_examples` in `/api/events`, synthetic edge-case text rows).
   - Render a **`PROXY DATA`** indicator on baseline benchmark cards noting `dataset.is_proxy_data === true` and non-co-located sensors.
3. **Cross-Modal Association vs Conflict:**
   - Check `fusion.association_type`:
     - `independent_same_habitat` (e.g. `bird` audio + `deer` image) is **NOT** a conflict; show both `fusion.associated_taxa` harmoniously.
     - Only `contradictory_same_subject` (`fusion.conflict === true`) renders a conflict alert.
     - Single-modality items carry `fusion.missing_optional_modality_note`; confidence is NOT penalized.
4. **Acoustic Overlap Disclaimer:**
   - Multi-label intervals (`audio.events`) must keep caption: *"Scored via multi-label overlapping 3 s windows (no waveform separation claimed)."*
5. **Satellite Telemetry Guardrail:**
   - Whenever `habitat` (`MODIS NDVI/EVI/LST`) is rendered, show `habitat.note`: *"Habitat context only — cannot detect animals."*

---

## 3. Media URLs & `"media not included"` Graceful Handling

- **Prefix with `{API_BASE_URL}`** for relative paths returned inside predictions/clusters (`spectrogram_url`, `crop_url`, or `file`).
- Curated media endpoints:
  - Audio: `GET /api/media/audio/{obs_id}.ogg` (or `.wav`)
  - Spectrogram image: `GET /api/media/spectrogram/{obs_id}.png`
  - Spectrogram JSON array: `GET /api/media/spectrogram_json/{obs_id}.json`
  - Camera-trap image: `GET /api/media/image/{obs_id}.jpg`
  - Animal crop: `GET /api/media/crop/{obs_id}.jpg`
  - Bundle check: `GET /api/media/status/{obs_id}` -> `{"media_included": true|false, "status": "included"|"media not included", "files": [...]}`
  - Attribution table: `GET /api/media/attribution`
- **Important Contract Behaviour (`"media not included"`):**
  - The deployment caps bundled media at `<= 40 MB`. Observations whose raw media are outside the bundle return **`200 OK` JSON**:
    ```json
    {
      "media_included": false,
      "status": "media not included",
      "kind": "audio",
      "requested": "OBS_XYZ.ogg",
      "detail": "Media for this observation is omitted from the <=40 MB curated deployment bundle."
    }
    ```
  - **UI rule:** Check `/api/media/status/{obs_id}` (or check response `Content-Type` starts with `application/json` -> `media_included === false`) before mounting `<audio>`/`<img>` so the player renders a clean *"Preview omitted from compact demo bundle"* card instead of a broken media icon.

---

## 4. Screen-to-Endpoint Map (All 10 Dashboard Views)

| # | Dashboard Screen | Primary Endpoints | Key Fields / UX Behavior |
|---|---|---|---|
| 1 | **Overview** | `GET /api/health`<br>`GET /api/metrics`<br>`GET /api/predictions?limit=20` | KPI cards (`state_counts`, `strict_end_to_end`, `candidate_including_ambiguous`, `ungated_closed_set`, `openset_auroc`), model strip (`audio_primary: clap` + `birdnet_3_0` gate, `vision_encoder: bioclip_2`), cold-start wake banner, proxy data banner. |
| 2 | **Recognition** | `GET /api/predictions` (`state`, `site`, `modality`, `search`, `sort_by`, `limit`, `offset`)<br>`GET /api/predictions/{obs_id}`<br>`GET /api/whatif/{obs_id}?drop=audio\|image`<br>`POST /api/analyze` | Searchable table + observation inspector drawer; shows `top_species`, `fusion.association_type`, `missing_optional_modality_note`, `evidence[]`, interactive drop-modality What-If simulator; handle `/api/analyze` `"not available in this deployment"`. |
| 3 | **Acoustic Lab** | `GET /api/events`<br>`GET /api/events?obs_id={obs_id}`<br>`GET /api/media/audio/{obs_id}.ogg`<br>`GET /api/media/spectrogram/{obs_id}.png`<br>`GET /api/media/spectrogram_json/{obs_id}.json` | Interactive spectrogram viewer + audio player + timed multi-label event timeline (`audio.events`: `start_s..end_s`, `canonical_label`, `confidence`); toggle **Simulated 2-Call Overlaps** (`simulated_overlap_examples`, `interval_precision`/`interval_recall`, `[SIMULATED]` badge). |
| 4 | **Camera Traps** | `GET /api/predictions?modality=image`<br>`GET /api/media/image/{obs_id}.jpg`<br>`GET /api/media/crop/{obs_id}.jpg`<br>`GET /api/media/status/{obs_id}` | Camera-trap frame viewer with MegaDetector `bbox_xywh_norm` overlay, `detector_category` (`animal\|person\|vehicle\|empty`), blur/brightness (`blur_var`, `brightness`), untrusted night/IR empty warning. |
| 5 | **Discovery** | `GET /api/umap`<br>`GET /api/umap?modality_space=audio\|image`<br>`GET /api/clusters`<br>`GET /api/twist-u1` | Separate 2D UMAP scatter plots for `audio` vs `image` embedding spaces (never merged!), cluster cards (`coherence`, `stability_ari`, `artefact_flag`, Cramer's V device/site/hour stats), plus real Xeno-canto novel acoustic signature metrics & attribution (`/api/twist-u1`). |
| 6 | **Unknown Registry** | `GET /api/registry`<br>`GET /api/clusters`<br>`GET /api/unknown-proof` | Promoted vs Candidate `UNKNOWN-*` table (`recurrence`, `coherence`, `stability_ari`, `nearest_known_species`), `"Potential discovery — not confirmed species"` framing, 4-set open-set vs forced-guess proof (`/api/unknown-proof`). |
| 7 | **Adaptation (Before / After)** | `GET /api/before-after`<br>`GET /api/adaption`<br>`GET /api/run/status` | Reconciled strict vs candidate vs ungated accuracy, BEFORE vs AFTER prototype promotion table, 3-split recording-disjoint recall/precision/ARI, new-class intrusion (`0/43`), measured CPU fit vs full head retrain timing, and Adaption AI usage log & quality runs. |
| 8 | **Ecology** | `GET /api/habitat/sites`<br>`GET /api/predictions` (`site`, `habitat` fields) | Nilgiris sites map/cards (`lat`, `lon`, `elevation_m`, `lst_c`, `ndvi`, `evi`, `can_detect_animals: false`), ecological plausibility flags (`habitat.plausibility`, `habitat.eco_anomaly`), mandatory satellite context disclaimer. |
| 9 | **Investigation Queue** | `GET /api/review/queue`<br>`POST /api/observations/{obs_id}/review`<br>`GET /api/observations/{obs_id}/history`<br>`GET /api/reviews/export`<br>`POST /api/speak` | Priority-ranked unreviewed candidates with 6-part `priority_breakdown`; review form supporting all 6 actions (`confirm`, `reject`, `correct_species`, `mark_uncertain`, `annotate_event_interval`, `review_cluster`); immutable audit trail + reassessment history viewer (`ai_output_mutated: false`); spoken summary button (`/api/speak` with browser TTS fallback); **Download Reviews** button (`/api/reviews/export`). |
| 10 | **Report** | `GET /api/report`<br>`GET /api/report?format=html`<br>`GET /api/audit`<br>`GET /api/media/attribution` | Embedded automated Investigation Report (`markdown` or iframe/link to `/api/report?format=html`), provenance & `[SIMULATED]` breakdown table, dataset integrity stats (`/api/audit`), CC media licences (`/api/media/attribution`). |

---

## 5. Ghost Population Screens (Bonus Mission `v2.2.0`)

**Ghost Wording Rules:** Always display `epistemic_note`: present every $\psi$, 95% credible interval, `GENUINE_LOSS`/`GHOST_DECLINE`/`FALSE_INCREASE` label, and driver attribution strictly as **probabilistic model estimates with uncertainty and observed associations — NOT confirmed causal proof**. Show **CAL Validation** metrics **before** or alongside BLIND outputs so users inspect out-of-sample reliability first.

| # | Ghost Screen | Primary Endpoints | Key Fields / UX Behavior |
|---|---|---|---|
| 11 | **Ghost Overview** | `GET /api/ghost/summary`<br>`GET /api/ghost/cal-validation` | CAL OOF CV Brier/AUROC/ECE/RMSE vs naive raw baseline FIRST; BLIND `mean_psi`, trend class counts, selected MILP cost (`<= 30`), offline + `frozen_params_sha256` badge. |
| 12 | **Data Audit** | `GET /api/ghost/audit` | Cleaning counters (exact/key dupes dropped, `%` string scores, negative `event_count` & out-of-range scores mapped missing, blank `reported_detection` -> missing never 0, habitat imputations, `effort == 0` excluded & `suspect_detections_on_unrun_surveys`, `joins_zero_loss_verified`). |
| 13 | **CAL Validation** | `GET /api/ghost/cal-validation`<br>`GET /api/ghost/detection-model` | Per-wave site-level RMSE (`W0..W3`) Bayes vs Naive, 95% interval coverage, 3-class directional confusion matrix (`LOSS/STABLE/GAIN`) Bayes vs Naive, $p_{11}/p_{10}$ calibration by effort & firmware (`F1`/`F2`), `model_score` ablation, and conditional independence dispersion check. |
| 14 | **Trend Map** | `GET /api/ghost/trends` (`split`, `region`, `species_id`, `guild`, `trend_class`, `masked_only`) | `CAL` & `BLIND` species/region/guild aggregates comparing `naive_delta` vs bias-corrected `delta_psi` `[delta_psi_low, delta_psi_high]`, highlighting `GHOST_DECLINE`, `FALSE_INCREASE`, and `masked_by_false_positives`. |
| 15 | **Site Detail** | `GET /api/ghost/sites` (`split`, `site_id`, `species_id`, `wave`)<br>`GET /api/ghost/trends?site_id=...` | Per-site/species `W0..W3` trajectory plotting `psi0`, posterior `psi` with 95% credible ribbon `[psi_low, psi_high]`, `raw_detection_rate`, `n_usable_surveys`, `total_effort`, `any_habitat_imputed` badge, and driver attribution deltas. |
| 16 | **Verification Plan** | `GET /api/ghost/optimizer` | CAL pseudo-blind capture comparison (`MILP` vs `Greedy` vs `Naive` vs `Random`), BLIND selected sites (`budget <= 30`, `>=2` per region), per-site expected value & rationale, and constraint pass/fail checks. |
