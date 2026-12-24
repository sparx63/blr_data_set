# Evaluation Criteria, Brief Requirements & Submission Matrix

> **Portal Status (`2026-12-23`):** `https://ootyhacks.hackhere.in` public landing inspected via headless Chrome. Detailed rubric/judge scoring weights are gated behind `https://ootyhacks.hackhere.in/final` (`01 // TEAM AUTHENTICATION — Team ID & Password`), and Chrome DevTools MCP timed out (`CONNECTION_TIMEOUT`). Please log into `https://ootyhacks.hackhere.in/final` to copy any internal organizer scoring sheet; meanwhile, all requirements from the three organizer briefs (Mission 02 base, Twist "The Uncharted Signal", Bonus "The Ghost Population", summarised in [Team Briefing PDF](../../../Downloads/Beyond%20the%20Canopy%20Team%20Briefing%20(Ooty%20Hacks%202026,%20Mission%2002).pdf) and [Project Report PDF](../../../Downloads/Beyond_the_Canopy_Project_Report.pdf)) are captured below as our evaluation criteria.

---

## 1. Mission 02: Beyond the Canopy (Base Platform)
- **A. Heterogeneous Data Preprocessing & Zero-Leakage Splits:** Ingest messy audio, images, video, and tables; audit corrupt files, exact/near duplicates, conflicts, and silent/dark frames; clean labels via taxonomy aliases; produce one canonical manifest and leakage-free recording/site-group splits.
- **B. Acoustic & Visual Recognition + QA Gates:** 3 s overlapping acoustic windows with pre-denoise SNR/wind/clipping quality flags and timed event intervals (`no waveform separation claimed`); camera-trap blur/exposure/night-IR QA + detector bounding boxes (`never trust empty on low-quality/dark frames`).
- **C. Evidence-Aware Multimodal Fusion:** Associate across modalities ONLY via explicit `obs_id`/`link_id` or site+timestamp window; treat non-conflicting multi-species pairs (`bird` audio + `deer` image) as independent same-habitat observations; never penalise missing optional modalities.
- **D. Unsupervised Pattern Discovery:** Separate-space embeddings per modality (`PCA -> HDBSCAN`, never merging audio and image coordinates); automated Cramér's V / chi-square artefact checks (`device`, `site`, `hour`).
- **E. Open-Set Recognition & Calibration:** Two-stage gate (Stage 1 biological gate -> Stage 2 `known | potential_unknown | ambiguous`), temperature scaling on `calib`, rank-averaged novelty scorers (`MSP`, `energy`, `kNN`, `Mahalanobis`) tuned strictly on `calib`, **never force an unfamiliar animal into a known class** (`0%` forced-guess failure baseline).
- **F. Ecological Context & Deterministic Explanations:** Bounded soft prior (`<= 0.25` weight) with satellite thermal guardrail (`can_detect_animals: false`), number-backed evidence items, ranked investigation priority, and interactive dashboard + API.

## 2. 12th-Hour Twist: "The Uncharted Signal"
- Handle incoming shift batch (real Xeno-canto unseen Indian birds + wild reference variants + simulated noise/blur/overlaps/missing modality/metadata conflicts) with zero retraining from scratch.
- Persistent `UNKNOWN-AUD-nn` / `UNKNOWN-IMG-nn` registry with recurrence, coherence, stability ARI, and artefact status; promote eligible clusters via frozen-backbone prototypes with minimal forgetting (`<= 3%` drop) and `0` old-class intrusion.
- Append-only prediction history & reassessment log (`ai_output_mutated: false`) separated from human review actions (`/api/observations/{id}/review`), plus automated HTML/Markdown investigation report.
- Mandatory **Adaption AI** workflow integration (curate cards, twist schema audit, explanation custom eval) with logged usage and offline core guarantee.

## 3. Bonus Mission: "The Ghost Population"
- **100% Offline Core (`no network calls, no API keys`):** Clean multi-source survey/detector tables (`1,153` duplicates, normalised IDs, `blanks -> MISSING`, exclude `active_minutes == 0` unrun surveys & suspect detections, `0` orphan joins).
- **Zero-Leakage CAL / BLIND Split:** Fit $p_{11}/p_{10}$, habitat prior $\psi_0$, and CAL site-cluster bootstraps on `CAL` only; freeze SHA-256 `frozen_params.json`; verify `CAL` out-of-fold validation (Brier, AUROC, ECE, RMSE, 95% CI coverage, trend confusion matrix vs naive baseline) **BEFORE** presenting any unverified `BLIND` estimates.
- **Debiased Trend Classification & Field Verification MILP:** Classify `GENUINE_LOSS`, `GHOST_DECLINE`, `FALSE_INCREASE` (`masked_by_false_positives`), `STABLE`, `GENUINE_GAIN`, `insufficient_data`; solve binary `scipy.optimize.milp` over candidate (`BLIND`) sites with `cost <= 30` and `>= 2` sites/region using posterior-only expected value; compare vs greedy and random feasible baselines on CAL pseudo-blind capture.

## 4. Hackathon Submission Constraints (From Portal & Briefs)
- Free tools only, zero billing, zero leaked secrets in git or working tree, reproducible single-command rebuild, honest labelling (`PROXY` / `SIMULATED` / `REAL`, `low-n` when `n < 30`, `"potential discovery"` / `"acoustic signature"` wording, never `"new species"`).
- Final portal submission (`https://ootyhacks.hackhere.in/final`) stays strictly under manual team-lead review (`never automated Submit`).
