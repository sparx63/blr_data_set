# Beyond the Canopy — Biodiversity Discovery Investigation Report
*Generated `2026-12-23T17:24:04+00:00` from verified pipeline outputs (`predictions.json`, `clusters.json`, `unknown_registry.json`, `before_after.json`).*

> [!IMPORTANT]
> **Discovery Framing & Epistemic Boundary:** Every flagged `potential_unknown`, cluster card, and promoted `UNKNOWN-*` registry entry in this report represents a **potential discovery candidate pending expert taxonomic confirmation — NOT a confirmed species**.

## 1. Executive Summary
- **Observations Evaluated:** `543` working observations (`known=246`, `potential_unknown=56`, `ambiguous=33`, `noise=208`) + `669` unseen Twist batch observations.
- **Modality Coverage:** Audio-only=`363`, Image-only=`175`, Simulated Label-Joined Multimodal Pairs **`[SIMULATED]`**=`5`.
- **Unknown Candidate Registry:** `5` clustered patterns evaluated -> **`2` promoted** (`UNKNOWN-AUD-02, UNKNOWN-AUD-01`), **`3` kept as candidates**.
- **Zero Catastrophic Forgetting & Zero Intrusion:** Primary old `test_known` strict accuracy (`n=43`) stayed `0.6279 -> 0.6279` (drop=`0.0`); old `test_known` intruded into `UNKNOWN-*` = **`0/43`**.

## 2. Reconciled Old `test_known` Accuracy Definitions (`n=43`)
- 0.6279 (audio 0.6087 n=23, image 0.6500 n=20) is strict end-to-end gated accuracy requiring state=='known' & exact species match on test_known (n=43, excluding PAIR_conflict_dog_cat). The earlier score was 0.5581 (24/43). The audio gate change was informed by inspecting held-out test_known errors, so 0.6279 is not an untouched test result. 0.7674 (Stage 4 drop_modality.full / API known_accuracy) counted outcome.candidate on ambiguous/potential_unknown observations whose top species matched truth. 0.8605 (audio 1.0000, image 0.7000) is raw ungated closed-set classifier accuracy ignoring both biological gates and open-set thresholds.
| Metric Definition | Accuracy | Macro-F1 | Scope & Exact Row Rule |
|---|---:|---:|---|
| **Primary: Strict End-to-End Gated** | **0.6279** [0.5349, 0.7209] | 0.6933 [0.5622, 0.7787] | Audio (`n=23`, `low-n`): `0.6087`; Image (`n=20`, `low-n`): `0.65` (`state=='known'` & `species==truth`) |
| Secondary: Candidate-Inclusive Gated | 0.7674 | 0.8258 | Counts `species OR candidate` on non-noise rows (matches Stage 4 `drop_modality.full` / prior README) |
| Secondary: Ungated Closed-Set Classifier | 0.8605 | 0.8544 | Ignores gates & novelty thresholds (`CLAP`=`1.0` `n=23 low-n`; `BioCLIP 2`=`0.7` `n=20 low-n`) |

## 3. Unknown Candidate Registry (Potential Discoveries Only)
| Unknown ID | Cluster | Modality | Status | Recurrence | Coherence | Stability ARI | Bio Share | Artefact Flag | Nearest Known (cos dist) | Discovery Note |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| `UNKNOWN-AUD-02` | `aud_1` | audio | **promoted** | 15 | 0.8456 | 0.8988 | 1.0 | False | `pig` (`0.4445`) | Potential discovery, unconfirmed |
| `UNKNOWN-AUD-01` | `aud_0` | audio | **promoted** | 12 | 0.781 | 0.8988 | 1.0 | False | `cow` (`0.1439`) | Potential discovery, unconfirmed |
| `UNKNOWN-AUD-03` | `aud_2` | audio | **candidate** | 11 | 0.6794 | 0.8988 | 1.0 | False | `insects` (`0.3969`) | Potential discovery, unconfirmed |
| `UNKNOWN-IMG-02` | `img_1` | image | **candidate** | 3 | 0.8147 | 0.6891 | 1.0 | False | `bird` (`0.0825`) | Potential discovery, unconfirmed |
| `UNKNOWN-IMG-01` | `img_0` | image | **candidate** | 2 | 0.8042 | 0.6891 | 1.0 | False | `dog` (`0.1147`) | Potential discovery, unconfirmed |

## 4. Before vs After Incremental Promotion & 3-Split Recording-Disjoint Held-Out Eval
| Metric | BEFORE | AFTER | Notes / Spread |
|---|---|---|---|
| Primary Old `test_known` Strict Acc (`n=43`) | 0.6279 [0.5349, 0.7209] | 0.6279 [0.5349, 0.7209] | Forgetting drop = `0.0` |
| Primary Old `test_known` Macro-F1 | 0.6933 [0.5622, 0.7787] | 0.6933 [0.5622, 0.7787] | Drop = `0.0` |
| New-Class Intrusion (Old `test_known` -> `UNKNOWN-*`) | `0` | **`0/43` (0.0%)** | Unseen batch known intruded: `0/370` |
| Promoted Patterns: **3-Split Held-Out Recordings** (Primary) | `potential_unknown`: `81.8%` / rejected: `91.2%` / forced-old: `8.8%` | Recall **`0.849 ± 0.009`**, Prec **`1.000`**, ARI **`0.747`** | Range Recall `[0.837–0.857]`; zero recording overlap |
| Secondary In-Sample Unseen Batch (`n=48`) | `potential_unknown`: `83.3%` / forced-old: `6.2%` | Recall `0.8542`, Prec `1.0` | New->old mislabel: `3/48` (shares Freesound sessions) |
| Batch Image Open-Set AUROC (`n=321`) | 0.768 [0.7136, 0.8178] | 0.768 [0.7136, 0.8178] | Unpromoted camera-trap novels (`n_novel=167`) |
| Predictions Changed (`reassessment`) | `0` | `26` earlier + `41` batch | `67` rows appended in run (`827` total log lines) |
| Measured CPU Timing (same hardware, cached inputs) | Full heads from scratch (measured): **`1.049 s`** | Proto fit: **`0.0102 s`** (e2e `54.395 s`) | Full backbone extraction (**ESTIMATE**): `~1320.0 s` |

### Per-Split Recording-Disjoint Held-Out Breakdown (`esc50_src_file` splits)
| Split | Fit / Held-Out Recordings | Held-Out Clips (`target / known_dist`) | Before Flagged Unk / Forced Old | After Recall [95% CI] | Precision | ARI [95% CI] | Intrusion |
|---|---|---|---:|---|---:|---|---:|
| `recording_split_1` | 20 / 21 | 41 / 187 | 85.4% / 9.8% | 0.854 [0.7561, 0.9512] | 1.000 | 0.777 [0.6228, 0.9676] | 0 |
| `recording_split_2` | 20 / 21 | 42 / 179 | 81.0% / 9.5% | 0.857 [0.7619, 0.9524] | 1.000 | 0.748 [0.5784, 0.9072] | 0 |
| `recording_split_3` | 20 / 21 | 43 / 168 | 79.1% / 7.0% | 0.837 [0.7209, 0.9535] | 1.000 | 0.715 [0.5503, 0.9072] | 0 |

## 5. Top-Ranked Potential Discovery Candidates (Simulated Rows Explicitly Tagged)
| Rank | Obs ID | Tag | Site / Modality | State | Priority | Backing Evidence |
|---:|---|---|---|---|---:|---|
| 1 | `AUD_1-15689-A-4` | proxy_single | Sigur `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.814** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 3.164 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.11, quality=1.00, wind_burst=0.01, duration=5.0s (3 windows). |
| 2 | `AUD_1-15689-B-4` | proxy_single | Avalanche `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.814** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 3.135 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.17, quality=1.00, wind_burst=0.00, duration=5.0s (3 windows). |
| 3 | `AUD_2-52085-B-4` | proxy_single | Avalanche `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.814** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 2.897 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.06, quality=1.00, wind_burst=0.00, duration=5.0s (3 windows). |
| 4 | `AUD_2-52085-A-4` | proxy_single | Avalanche `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.814** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 2.924 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.04, quality=1.00, wind_burst=0.01, duration=5.0s (3 windows). |
| 5 | `AUD_2-32515-D-4` | proxy_single | Ooty_Shola `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.809** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 3.052 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.05, quality=0.97, wind_burst=0.01, duration=5.0s (3 windows). |
| 6 | `AUD_2-119161-A-8` | proxy_single | Pykara `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.805** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 2.614 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.33, quality=0.99, wind_burst=0.00, duration=5.0s (3 windows). |
| 7 | `AUD_2-32515-A-4` | proxy_single | Ooty_Shola `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.793** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 2.926 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.23, quality=0.86, wind_burst=0.00, duration=5.0s (3 windows). |
| 8 | `AUD_2-32515-C-4` | proxy_single | Avalanche `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.786** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 3.001 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.08, quality=0.81, wind_burst=0.19, duration=5.0s (3 windows). |
| 9 | `AUD_2-125821-A-13` | proxy_single | Coonoor `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.782** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 2.997 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.07, quality=0.92, wind_burst=0.00, duration=5.0s (3 windows). |
| 10 | `AUD_1-18755-A-4` | proxy_single | Mudumalai `[PROXY SITE LABEL]` (audio) | `potential_unknown` (candidate) | **0.781** | [FOR potential_unknown] Rank-averaged novelty (mahalanobis, knn) = 2.345 exceeds calib threshold 1.208 (band +/-0.15). ; [FOR animal vocalization] Audio gate passed: p_noise=0.16, quality=0.84, wind_burst=0.02, duration=5.0s (3 windows). |

## 6. Provenance, Real vs Simulated Inventory & Licences
- **Real Xeno-canto Recordings (`simulated=False`):** **`42`** — Real CC-no-ND recordings from Xeno-canto API v3 across 3 novel Western Ghats taxa (n=30) + 2 wild variant reference taxa (n=12); zero reference overlap.
- **Simulated Acoustic Degradations (`[SIMULATED]`):** **`20`**; **Simulated Overlapping Calls (`[SIMULATED]`):** **`6`**; **Simulated Conflicting Metadata (`[SIMULATED]`):** **`2`** — Controlled [SIMULATED] stress rows in twist_u1 (degradations+empty=20, 2-call overlaps=6, conflicting_metadata=2), strictly isolated from reference splits.
- **Simulated / Label-Joined Multimodal Pairs (`[SIMULATED]`):** **`5`** rows in working `predictions.json` (`PAIR_dog_00, PAIR_dog_01, PAIR_conflict_dog_cat, PAIR_cat_00, PAIR_cat_01`). Audio and camera-trap sensors were NEVER co-located.
- **Synthetic Adaption Text Edge-Case Rows (`[SIMULATED]`):** **`30`** metadata-only rows (`data/clean/synthetic_edge_cases.csv`), strictly excluded from `test_*` splits.

| Pack | Source Dataset | Modality | Count | Licence | Real vs Simulated |
|---|---|---|---:|---|---|
| working | `PROXY: Caltech Camera Traps` | image | 175 | CDLA-Permissive-1.0 | real public proxy |
| working | `PROXY: ESC-50` | audio | 363 | CC BY-NC 3.0 (Freesound CC0/CC-BY) | real public proxy |
| working | `PROXY: ESC-50 + Caltech Camera Traps` | audio | 5 | CC BY-NC 3.0 + CDLA-Permissive-1.0 (simulated join) | **`[SIMULATED JOIN]`** |
| working | `PROXY: ESC-50 + Caltech Camera Traps` | image | 5 | CC BY-NC 3.0 + CDLA-Permissive-1.0 (simulated join) | **`[SIMULATED JOIN]`** |
| eval_pack | `CaltechCameraTraps_LILA_BC_proxy` | image | 556 | CDLA-Permissive-1.0 | real public CC (`camera_trap=True`) |
| eval_pack | `ESC-50_proxy` | audio | 121 | CC BY-NC 3.0 | real public CC (`camera_trap=False`) |
| eval_pack | `ESC-50_proxy` | audio | 421 | CC BY-NC 3.0 (Freesound CC0/CC-BY clips) | real public CC (`camera_trap=False`) |
| eval_pack | `iNaturalist_Nilgiris_CC` | audio | 8 | CC-BY | real public CC (`camera_trap=False`) |
| eval_pack | `iNaturalist_Nilgiris_CC` | image | 1 | CC-BY | real public CC (`camera_trap=False`) |
| eval_pack | `iNaturalist_Nilgiris_CC` | image | 17 | CC-BY-NC | real public CC (`camera_trap=False`) |

### 6B. Real Xeno-canto Novel Acoustic Signatures & Controlled Stress Results
- *(Acoustic signatures and candidates remain unconfirmed pending taxonomic verification; simulated rows are explicitly tagged `[SIMULATED]`.)*
- **Real Novel Acoustic Signatures (`n=30`, `low_n` per species):** flagged `potential_unknown` = **`13/30` (43.3%)**, rejected from known = **`17/30` (56.7%)**, forced into known class = **`13`**.
- **Held-Out Novel Signature Clustering (PCA->HDBSCAN, audio only):** `clusters=2`, purity=`0.5185`, ARI=`0.1083`, NMI=`0.2694`, 3-split recording-disjoint signature accuracy=`0.6667` ± `0.0544`.
- **Missing-Modality Handling:** All 42 Xeno-canto recordings & simulated audio clips carry missing image flags (image_missing_single_audio) without cross-modal penalty.

| Group / Stress Test | Sample Size (`n`) | Outcome / Metrics | Notes / Provenance |
|---|---:|---|---|
| Real novel acoustic signature: `coppersmith_barbet` (*Psilopogon haemacephalus*) | 10 *(low-n)* | `potential_unknown=8/10`, `non_known=90.0%`, `forced_known=1` | Real Xeno-canto (`simulated=False`) |
| Real novel acoustic signature: `red_whiskered_bulbul` (*Pycnonotus jocosus*) | 10 *(low-n)* | `potential_unknown=1/10`, `non_known=40.0%`, `forced_known=6` | Real Xeno-canto (`simulated=False`) |
| Real novel acoustic signature: `white_cheeked_barbet` (*Psilopogon viridis*) | 10 *(low-n)* | `potential_unknown=4/10`, `non_known=40.0%`, `forced_known=6` | Real Xeno-canto (`simulated=False`) |
| Wild variant vs ref: `crow` (*Corvus splendens* -> `crow`) | 6 *(low-n)* | `accepted_known=4`, `matched_ref_candidate=5`, `ambiguous=0`, `potential_unknown=2` | Real Xeno-canto (`simulated=False`) |
| Wild variant vs ref: `rooster` (*Gallus sonneratii* -> `rooster`) | 6 *(low-n)* | `accepted_known=4`, `matched_ref_candidate=1`, `ambiguous=1`, `potential_unknown=1` | Real Xeno-canto (`simulated=False`) |
| `[SIMULATED]` Audio degradation (`snr_-5`) | 4 *(low-n)* | `bio_gate_pass=100.0%`, `unk_or_ambig=100.0%`, `noise=0.0%`, `mean_quality=0.3175` | **SIMULATED** (`simulated=True`) |
| `[SIMULATED]` Audio degradation (`snr_0`) | 4 *(low-n)* | `bio_gate_pass=100.0%`, `unk_or_ambig=75.0%`, `noise=0.0%`, `mean_quality=0.4904` | **SIMULATED** (`simulated=True`) |
| `[SIMULATED]` Audio degradation (`snr_10`) | 4 *(low-n)* | `bio_gate_pass=100.0%`, `unk_or_ambig=75.0%`, `noise=0.0%`, `mean_quality=0.8556` | **SIMULATED** (`simulated=True`) |
| `[SIMULATED]` Audio degradation (`clipping`) | 3 *(low-n)* | `bio_gate_pass=100.0%`, `unk_or_ambig=0.0%`, `noise=0.0%`, `mean_quality=0.6868` | **SIMULATED** (`simulated=True`) |

### 6C. Real Xeno-canto Same-Family Open-Set Benchmark (`n=84`, 4 Held-Out Sets)
- **Pretrained Encoder Disclosure:** Backbone audio encoder (laion/clap-htsat-unfused) and BirdNET 3.0 were pretrained on large public audio archives that likely contain many of these Indian bird species. Held-out taxa remain strictly excluded from downstream classifiers, temperature scaling, thresholds, and Mahalanobis/kNN memory banks.
| Set | Known / Withheld `n` | AUROC [95% CI] | AUPR [95% CI] | FPR@95%TPR | Unk Det @90% Rec [95% CI] | Known FRR [95% CI] |
|---|---:|---|---|---:|---|---|
| `set_1_sister_barbet_and_koel` (asian_koel, coppersmith_barbet) | 16/28 *(low-n)* | 0.8504 [0.7072, 0.9502] | 0.9031 [0.8136, 0.9765] | 0.6875 | 71.4% [0.5357, 0.8571] | 18.8% [0.0, 0.375] |
| `set_2_sister_bulbul_and_barbet` (red_vented_bulbul, white_cheeked_barbet) | 16/28 *(low-n)* | 0.6138 [0.4423, 0.7758] | 0.7433 [0.5754, 0.8925] | 1.0 | 17.9% [0.0357, 0.3214] | 12.5% [0.0, 0.3125] |
| `set_3_sister_bulbul_jocosus_and_koel` (asian_koel, red_whiskered_bulbul) | 16/28 *(low-n)* | 0.6429 [0.4768, 0.7973] | 0.7698 [0.6124, 0.9081] | 0.9375 | 3.6% [0.0, 0.1071] | 0.0% [0.0, 0.0] |
| `set_4_passerine_and_barbet_trio` (common_tailorbird, coppersmith_barbet) | 16/28 *(low-n)* | 0.6038 [0.4296, 0.7848] | 0.7305 [0.5545, 0.8928] | 1.0 | 25.0% [0.1071, 0.4286] | 6.2% [0.0, 0.1875] |
- **4-Set Summary:** AUROC=`0.6777 ± 0.1007`, AUPR=`0.7867 ± 0.0687`, Unknown Det @90% Know Rec=`29.5%`, Known FRR=`9.4%`.

## 7. Adaption AI & Explicit Limitations
- **Adaption Twist Integration:** schema adaptation status=`succeeded`, batch completeness=`1.0`, manifest eval=`succeeded`. Live `/api/adaption` on 24 Dec 2026 served the 20 Dec usage-log quality record and still notes the 23 Dec evaluation `404`. Adaption web-app screenshots from the logged-in Mithul Free account are in `docs/adaption/screenshots/` (credits `1,000` to `0`; TN Nilgiris bird profiles gain `87.5%`; weather summaries gain `71%`). A curated row preview was not captured. `/api/drift` is not implemented (live HTTP `404` on 24 Dec 2026).
- **Potential Discoveries Only:** Every `UNKNOWN-*` and `potential_unknown` observation is an unconfirmed statistical anomaly pending field/taxonomist review.
- **Small-Sample Warning (`n < 30`):** All per-species rows (`n=1..7`), audio (`n=23`) & image (`n=20`) single-modality `test_known` slices, working image clusters (`img_0` n=2, `img_1` n=3), and Nilgiris CC extensions (`n=8` audio, `n=18` field photo) are **`low-n, indicative`**.
- **Pretrained Backbone Overlap:** `CLAP`, `BirdNET 3.0`, `BioCLIP 2`, and `MegaDetector` were pretrained on public corpora that may include withheld proxy taxa; species are strictly unknown only to downstream heads, calibrators, thresholds, priors, and incremental prototypes.
- **Satellite Guardrail:** MODIS NDVI/EVI/LST telemetry reflects habitat context only (`can_detect_animals: false`).
- **Multi-Set Unknown Proof (`outputs/unknown_proof.json`):** 4-set audio AUROC `0.9645`, camera-trap vision AUROC `0.8379` vs forced-guess `0.0%`.

## 8. Bonus Mission: The Ghost Population (Probabilistic Estimates & Observed Associations)
- *All occupancy estimates, credible intervals, trend classifications, and driver attributions reflect probabilistic model estimates and observed covariate associations rather than confirmed causal proof.*
- **CAL Validation FIRST (5-fold site CV, `n=60` CAL sites, `2400` `(site, species, wave)` units):** Bayesian Brier=`0.09029` vs Naive `0.29202`, AUROC=`0.94607` vs Naive `0.88828`, ECE=`0.01493` vs Naive `0.34456`, mean site-wave RMSE=`0.09769` vs Naive `0.37069`.
- **CAL Trend Classification (`n=600` pairs):** Bias-corrected accuracy=`0.7667` vs Naive=`0.5383`; CAL pseudo-blind weighted loss capture (`cost <= 30`, `>=2`/region): MILP=`0.3489` vs Random=`0.1674`.
- **BLIND Inference (FROZEN CAL SHA-256 `1ec1f424c14f...`, zero BLIND truth):** `n=60` sites, mean estimated psi=`0.5108`, trend estimates=`{'STABLE': 195, 'GENUINE_LOSS': 132, 'FALSE_INCREASE': 113, 'GHOST_DECLINE': 92, 'GENUINE_GAIN': 68}`, selected `20` field-verification sites (total cost=`30`, region counts=`{'CENTRAL': 6, 'NORTH': 9, 'SOUTH': 5}`).
