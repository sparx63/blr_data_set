# Experiments & Benchmarks Log

Every metric below is `VERIFIED` from a recorded CLI run with explicit split and command.

## Stage 3 Run (2026-12-19T17:30:02+00:00)
- **Command:** `python -m src.models.train --config configs/default.yaml --save-media`
- **Data mode:** `proxy` (`548` rows: `368` audio clips / `1104` windows, `180` images; `0` failures)
- **Models:** audio=`birdnet_3_0-onnx-fp32`, audio_secondary=`disabled`, vision_detector=`megadetector-MDV5A`, vision_encoder=`bioclip_2 (hf-hub:imageomics/bioclip-2)`
- **Measured CPU Latency (cache-miss extraction):** audio_window=`180.84 ms/window` (`542.52 ms/clip`), vision=`2964.79 ms/image` (`51.98s` warm rerun via `cache/*.npz`)
- **Audio Head (`logreg`):** `val_known` LR acc=`0.88` / F1=`0.8693`, MLP acc=`0.76` / F1=`0.7394`
  - `calib` temperature scaling (`T=0.5842`): ECE before=`0.099092` -> after=`0.100258` (NLL `1.024255` -> `0.986904`)
  - `val_known` (n=25): acc=`0.88`, macro_F1=`0.8693`, ECE=`0.113497`, clean_acc=`0.875` (n=16), low_q_acc=`0.8889` (n=9)
  - `test_known` (n=23): acc=`0.9565`, macro_F1=`0.9619`, ECE=`0.074542`, per_class_recall=`{'bird': 1.0, 'cat': 1.0, 'cow': 1.0, 'crow': 1.0, 'dog': 0.6667, 'hen': 1.0, 'insects': 1.0, 'pig': 1.0, 'rooster': 1.0}`, clean_acc=`0.9444` (n=18), low_q_acc=`1.0` (n=5)
  - Gate (`test_known+test_unknown` / `test_noise`): bio_pass=`0.6607` (n=56), noise_catch=`1.0` (n=47), untrusted_empty_ambiguous=`0`
- **Vision Head (`mlp`):** `val_known` LR acc=`0.8667` / F1=`0.8648`, MLP acc=`0.9333` / F1=`0.9481`
  - `calib` temperature scaling (`T=2.4664`): ECE before=`0.168095` -> after=`0.201134` (NLL `1.260282` -> `0.861224`)
  - `val_known` (n=15): acc=`0.9333`, macro_F1=`0.9481`, ECE=`0.294146`, clean_acc=`0.9231` (n=13), low_q_acc=`1.0` (n=2)
  - `test_known` (n=20): acc=`0.65`, macro_F1=`0.6177`, ECE=`0.154182`, per_class_recall=`{'bird': 1.0, 'cat': 0.25, 'coyote': 0.5, 'deer': 1.0, 'dog': 0.3333, 'opossum': 1.0, 'raccoon': 0.5}`, clean_acc=`0.5625` (n=16), low_q_acc=`1.0` (n=4)
  - Gate (`test_known+test_unknown` / `test_noise`): bio_pass=`0.8657` (n=67), noise_catch=`1.0` (n=6), untrusted_empty_ambiguous=`0`

## Stage 4 Open-Set, Fusion & Ecology (2026-12-23T08:25:38+00:00)
- **Command:** `python -m src.openset.run --config configs/default.yaml`
- **Open-Set Scorers (`test_known` vs held-out `test_unknown`, thresholds on `calib` ONLY):**
| Modality | Method | AUROC | AUPR | FPR@95%TPR | Selected |
|---|---|---:|---:|---:|---|
| audio | msp | 0.9212 | 0.9165 | 0.2174 | no |
| audio | energy | 0.913 | 0.9082 | 0.2609 | no |
| audio | knn | 0.9497 | 0.9631 | 0.2174 | yes |
| audio | mahalanobis | 0.9647 | 0.9709 | 0.1304 | yes |
| audio | **rank_avg(mahalanobis,knn)** | **0.9552** | **0.9617** | **0.1739** | calib_th=1.2082 |
| vision | msp | 0.6514 | 0.7066 | 0.55 | yes |
| vision | energy | 0.6653 | 0.7236 | 0.5 | yes |
| vision | knn | 0.55 | 0.6602 | 0.7 | no |
| vision | mahalanobis | 0.5653 | 0.6407 | 0.65 | no |
| vision | **rank_avg(energy,msp)** | **0.6403** | **0.6969** | **0.65** | calib_th=1.3444 |
- **Noise vs Biological Gate (`test_noise` vs `test_known + test_unknown`):**
  - `audio` (n=103, noise=47): AUROC=`0.9611`, AUPR=`0.9365`, FPR@95%TPR=`0.1607`
  - `vision` (n=73, noise=6): AUROC=`0.9328`, AUPR=`0.4`, FPR@95%TPR=`0.1343`
- **Drop-Modality Fusion Ablation (`test_known`):**
  - `full`: accuracy=`0.7674` (n=43), macro_F1=`0.7668`, paired_acc=`1.0` (n=3)
  - `drop_audio`: accuracy=`0.3023` (n=43), macro_F1=`0.2955`, paired_acc=`1.0` (n=3)
  - `drop_image`: accuracy=`0.4651` (n=43), macro_F1=`0.5139`, paired_acc=`1.0` (n=3)
- **Withheld-Species Experiment (fixed target known recall = 0.90 on `calib`):**
| Set | Modality | Withheld Species | AUROC | Known Recall | Unknown Flagged @th | Strict (+band) |
|---|---|---|---:|---:|---:|---:|
| config_held_out | audio | frog, sheep, bobcat, fox | 0.9552 | 0.8696 | 0.875 | 0.875 |
| config_held_out | vision | frog, sheep, bobcat, fox | 0.6403 | 0.9 | 0.1389 | 0.0833 |
| withheld_set_1 | audio | cow, insects, coyote, opossum | 1.0 | 0.8125 | 1.0 | 1.0 |
| withheld_set_1 | vision | cow, insects, coyote, opossum | 0.637 | 0.8667 | 0.0 | 0.0 |
| withheld_set_2 | audio | crow, pig, deer, raccoon | 0.9737 | 0.8947 | 1.0 | 1.0 |
| withheld_set_2 | vision | crow, pig, deer, raccoon | 0.7667 | 0.7333 | 0.6364 | 0.6364 |
| withheld_set_3 | audio | hen, rooster, cat, bird | 1.0 | 1.0 | 1.0 | 1.0 |
| withheld_set_3 | vision | hen, rooster, cat, bird | 0.7885 | 0.8462 | 0.7 | 0.7 |
- **Withheld Spread (audio, n_sets=4):** mean_unknown_recall=`0.9688` (range `0.875..1.0`, std=`0.0541`), mean_AUROC=`0.9822` (`0.9552..1.0000`)
- **Withheld Spread (vision, n_sets=4):** mean_unknown_recall=`0.3688` (range `0.0..0.7`, std=`0.3042`), mean_AUROC=`0.7081` (`0.6370..0.7885`)

## Stage 5 Discovery, Priority & Explanations (2026-12-23T08:25:58+00:00)
- **Command:** `python -m src.discovery.run --config configs/default.yaml`
| Modality | Points Clustered | Clusters | Silhouette | Stability ARI | Labelled n | Purity | ARI (vs held-out) | NMI | Artefact Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| audio | 50 | 3 | 0.5011 | 0.8988 | 33 | 0.963 | 0.8279 | 0.7642 | 0 |
| image | 6 | 2 | 0.1237 | 0.6891 | 6 (low-n, indicative) | 0.8 | 0.3182 | 0.6853 | 0 |
- **Priority & Explanations:** Merged into `outputs/predictions.json` (`543` validated observations; artefact demoted=0).

## Twist Stage R2 / S — Incremental Learning, Recording-Disjoint Held-Out Eval & Credibility Fixes (2026-12-23T08:28:57+00:00)
- **Command:** `python -m src.incremental.engine --config configs/default.yaml`
- **Accuracy Reconciliation (`test_known`, `n=43`):** Primary **strict end-to-end gated accuracy** (`state=='known' & species==true`) = **`0.6279`** (audio `0.6087` `n=23 low-n`, image `0.65` `n=20 low-n`). Earlier score `0.5581`. The audio gate change was informed by inspecting held-out `test_known` errors, so `0.6279` is not an untouched test result. Secondary candidate-inclusive (`species or candidate`) = `0.7674`; Secondary ungated closed-set = `0.8605`.
| Metric | BEFORE | AFTER | Delta / Spread | Notes |
|---|---|---|---|---|
| Primary Old `test_known` Strict Acc (`n=43`) | 0.6279 [0.5349, 0.7209] | 0.6279 [0.5349, 0.7209] | Forgetting drop = `0.0` | Old weights frozen; tol `<= 0.03` |
| Primary Old `test_known` Strict Macro-F1 | 0.6933 [0.5622, 0.7787] | 0.6933 [0.5622, 0.7787] | Forgetting drop = `0.0` | — |
| New-Class Intrusion (Old `test_known` -> `UNKNOWN-*`) | `0` | **`0/43` (0.0%)** | Batch known intruded: `0/370` | Empirical radius `max(0.65, 0.82*p10_cos)` + known centroid margin |
| Promoted Patterns (`UNKNOWN-AUD-01/02`, **3-Split Held-Out Recordings**) | `potential_unknown` `81.8%` / rejected `91.2%` / forced-old `8.8%` | Recall **`0.849 ± 0.009`**, Prec **`1.000 ± 0.000`**, ARI **`0.747`** | Range Recall `[0.837–0.857]` | Strictly recording-disjoint (`n_target=37..39` clips/split, zero `src_file` overlap) |
| Secondary In-Sample Unseen Batch (`n=48`) | `potential_unknown` `83.3%` / forced-old `6.2%` | Recall `0.8542`, Prec `1.0` | New->old mislabel: `3/48` | Shares Freesound `src_file` sessions with working pool |
| Batch Image Open-Set AUROC (`n=321`) | 0.768 [0.7136, 0.8178] | 0.768 [0.7136, 0.8178] | Unpromoted camera-trap novels (`n_novel=167`) | Audio batch had `0` remaining unpromoted unknowns |
| Predictions Changed (`reassessment`) | `0` | `26` earlier + `41` batch | `67` history rows appended | Append-only JSONL |
| Measured CPU Runtime (prototype fit vs full head retrain) | Full heads from scratch (measured): **`1.049 s`** | Proto fit: **`0.0102 s`** (e2e `54.395 s`) | Full backbone extraction (**ESTIMATE**): `~1320.0 s` | Measured on identical CPU hardware |

### Real Xeno-canto Novel Acoustic Signatures & Stress Suite (`Stage U1`, real=`42`, simulated=`28`)
- **Real Novel Acoustic Signatures (`n=30` distinct CC-no-ND recordings):** flagged `potential_unknown` = **`13/30` (43.3%)**, non-known rejection = **`17/30` (56.7%)**, forced into known class = **`13`**.
- **Known-species variants (`n=12`, live `/api/twist-u1` 24 Dec 2026):** crow `4/6` known and `2/6` potential_unknown; rooster mapping `4/6` known, `1/6` ambiguous, `1/6` potential_unknown. Clip-level table: `docs/WRITEUP.md`.
- **Novel Signature Clustering (audio space, PCA->HDBSCAN):** purity=`0.5185`, ARI=`0.1083`, NMI=`0.2694`; 3-split recording-disjoint signature accuracy=`0.6667` ± `0.0544`.


## Twist Stage R2 / S — Incremental Learning, Recording-Disjoint Held-Out Eval & Credibility Fixes (2026-12-23T08:28:29+00:00)
- **Command:** `python -m src.incremental.engine --config configs/default.yaml`
- **Accuracy Reconciliation (`test_known`, `n=43`):** Primary **strict end-to-end gated accuracy** (`state=='known' & species==true`) = **`0.6279`** (`27/43`). Earlier score **`0.5581`** (`24/43`). The audio gate change was informed by inspecting held-out `test_known` errors; `audio_min_quality_floor=0.04` was then fitted on `calib`. **`0.6279` is not an untouched test result.** Audio `0.6087` `n=23 low-n`, image `0.6500` `n=20 low-n`. Secondary candidate-inclusive = `0.7674`; Secondary ungated closed-set = `0.8605`.
| Metric | BEFORE | AFTER | Delta / Spread | Notes |
|---|---|---|---|---|
| Primary Old `test_known` Strict Acc (`n=43`) | 0.6279 [0.5349, 0.7209] | 0.6279 [0.5349, 0.7209] | Forgetting drop = `0.0` | Old weights frozen; tol `<= 0.03` |
| Primary Old `test_known` Strict Macro-F1 | 0.6933 [0.5622, 0.7787] | 0.6933 [0.5622, 0.7787] | Forgetting drop = `0.0` | — |
| New-Class Intrusion (Old `test_known` -> `UNKNOWN-*`) | `0` | **`0/43` (0.0%)** | Batch known intruded: `0/370` | Empirical radius `max(0.65, 0.82*p10_cos)` + known centroid margin |
| Promoted Patterns (`UNKNOWN-AUD-01/02`, **3-Split Held-Out Recordings**) | `potential_unknown` `81.8%` / rejected `91.2%` / forced-old `8.8%` | Recall **`0.8493 ± 0.0087`**, Prec **`1.000 ± 0.000`**, ARI **`0.7467 ± 0.0256`** | Range Recall `[0.8372–0.8571]` | Strictly recording-disjoint (zero `src_file` overlap) |
| Measured CPU Runtime (prototype fit vs full head retrain) | Full heads from scratch (measured): **`1.049 s`** | Proto fit: **`0.0102 s`** (core `54.395 s`) | Full backbone extraction (**ESTIMATE**): `~1320.0 s` | Measured on identical CPU hardware |

### Hardening Stage — Audio Gate Diagnosis (`calib`-Only Fix) & Frozen-Split Benchmarks
- **Baseline Known Audio Misses (`test_known`, `n=23`, strict `11/23=0.4783` vs ungated `23/23=1.000`):**
  - `6/12` misses from Stage 1 biological gate (`pb < 0.34`, `BirdNET` under-scores non-avian taxa): `4/4` `insects` (`pb=0.106..0.331`, `bn_a=0.005..0.083`) and `2/3` `cow` (`AUD_2-103426-A-3` `pb=0.010`, `AUD_2-103427-A-3` `pb=0.278`). Cannot lower `audio_bio_threshold` below `0.34` on `calib` (`n=19` bio all `>=0.388`; `n=25` noise max `0.335`) without overfitting & letting noise pass.
  - `3/12` misses from shared `min_quality_floor=0.15` despite passing `bio_gate` (`pb>=0.63`) and clean `novelty <= 0.128`: `AUD_1-79113-A-5` (`cat`, `q=0.073`), `AUD_2-72547-B-14` (`bird`, `q=0.050`), `AUD_2-72547-C-14` (`bird`, `q=0.050`). On `calib` ONLY, `3/19` bio rows failed identically (`q=0.050`), with `0/25` noise reaching Stage 2. Setting `fusion.audio_min_quality_floor=0.04` (keeping `image` at `0.15`) raises **`calib` strict bio accuracy `14/19 (0.7368) -> 17/19 (0.8947)`** (`calib` noise `23/25=0.9200`), raising **`test_known` audio strict `11/23 (0.4783) -> 14/23 (0.6087)`** and **overall `test_known` `24/43 (0.5581) -> 27/43 (0.6279)`** with zero change to `test_unknown` (`27/32=0.8438`) or `test_noise` (`42/47=0.8936`).
  - `3/12` misses from Stage 2 open-set novelty above known cutoff (`nov > 1.0582`): `AUD_1-69641-A-3` (`cow`, `nov=1.440`), `AUD_2-134049-A-6` (`hen`, `nov=1.947`), `AUD_2-72547-A-14` (`bird`, `nov=1.295`) — expected under `calib` `calibration_tpr_known=0.90`.
- **Frozen-Split Hardening Benchmarks (`python -m scripts.eval_hardening_ablation`, `outputs/hardening_ablation.json`):**
  - **Split Conformal (`alpha=0.10`, fitted on `calib`):** Audio (`n_cal=16, n_test=23`): coverage `1.000`, singleton `0.9565`, empty-set `test_unknown` recall (`n=32`) = **`0.0`**; Vision (`n_cal=15, n_test=20`): coverage `1.000`, singleton `0.25`, multiset `0.75`, empty-set `test_unknown` recall (`n=46`) = **`0.0`**. Diagnostic only — **not kept** because conformal empty sets get `0%` unknown recall vs Stage 2 `rank_avg` (`87.5%` audio).
  - **Calibration (`ECE / Brier` before -> after `T`):** Audio (`T=0.4337`, `test_known n=23`): ECE **`0.0471 -> 0.0195`**, Brier **`0.0253 -> 0.0146`** (**helps, kept**); Vision (`T=1.3389`, `n=20`): ECE `0.1680 -> 0.1706`, Brier `0.2543 -> 0.2598` (`val_known n=15`: `0.1925 -> 0.1864`). Risk-coverage (`test_known n=43`): cov `1.0` -> acc `0.8605`; cov `0.9` -> `0.9487`; cov `0.8` -> `1.0000`.
  - **Ablation (`test_known n=43`, 95% CI):** Backbone closed-set `0.8605 [0.7442, 0.9535]` -> `+bio_gate` `0.6977 [0.5581, 0.8372]` -> `+openset` `0.6279 [0.4884, 0.7674]` -> `+eco_prior & full fusion` `0.6279 [0.4884, 0.7674]`; modality dropout candidate acc: `drop_audio=0.3023`, `drop_image=0.4651` (`n=43`).

## Stage U Item 6 — Real Xeno-canto Wildlife Open-Set Benchmark (2026-12-20T03:57:08+00:00)
- **Command:** `python -m scripts.eval_xc_openset --config configs/default.yaml`
- **Cohort:** `84` real CC-no-ND Xeno-canto India recordings across `6` bird species (`low-n indicative` per-split slices when `n < 30`).
- **Mean ± Std Across 4 Sets:** AUROC=`0.6777 ± 0.1007`, AUPR=`0.7867 ± 0.0687`, FPR@95=`0.9062`, Unknown Det @90% Known Rec=`29.5%`, Known FRR=`9.4%`. This is the CLAP result. A BirdNET embedding ablation on the same 84 clips was not run.

## Bonus Mission — The Ghost Population (`python -m src.ghost.run --config configs/default.yaml`)
- **CAL Validation FIRST (`n=60` CAL sites, `2,400` site×species×wave units, 5-fold site GroupKFold CV, `B=150` CAL-site bootstraps):**
  - Bayesian OOF CV: **Brier `0.09029`**, Log-Loss `0.29058`, **AUROC `0.94607`**, **ECE `0.01493`**, Mean site-wave **RMSE `0.09769`** (vs Naive raw-detection baseline: Brier `0.29202`, AUROC `0.88828`, ECE `0.34456`, RMSE `0.37069`).
  - CAL Trend Accuracy (`n=600`): **Bayes `0.7667`** vs **Naive `0.5383`** (`GHOST_DECLINE` `n=91`: `80.22%` truly stable; `FALSE_INCREASE` `n=124`: `83.87%` truly non-gain).
  - CAL Pseudo-Blind MILP weighted loss capture: `0.3489` (`flagged_loss_precision=0.600`) vs Random `0.1674`.
- **BLIND Inference (`n=60` sites, `2,400` units, zero hidden truth):** Mean estimated $\psi = 0.5108$; trends: `STABLE=195`, `GENUINE_LOSS=132` (`2` masked by false positives), `FALSE_INCREASE=113`, `GHOST_DECLINE=92`, `GENUINE_GAIN=68`; MILP selected `20` BLIND sites (`cost=30/30`: `CENTRAL=6`, `NORTH=9`, `SOUTH=5`).
