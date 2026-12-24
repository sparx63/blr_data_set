# Stage 5A Unknown-Species Detection Proof (`[VERIFIED]`, Proxy Evaluation Pack)

Run command: `python -m scripts.prove_unknown --config configs/default.yaml` (seed=`42`)
Backbones: Audio `clap` | Vision `bioclip_2` (`whole_frame`)

> [!IMPORTANT]
> IMPORTANT DISCLOSURE: Upstream frozen feature backbones (CLAP, BirdNET 3.0, BioCLIP 2, MegaDetector MDV5A) were pretrained on broad public bioacoustic and natural-history corpora that may include these species. Within Beyond the Canopy, held-out species and all matching taxonomy aliases are strictly unknown to our trained linear/MLP species heads, temperature calibrators, known-species inventory, open-set thresholds, ecological prior, and Adaption curation inputs. All benchmark packs use proxy public sources (ESC-50, LILA BC Caltech Camera Traps, iNaturalist Nilgiris CC); audio and camera-trap sensors were NEVER co-located.

## Side-by-Side Summary Across Held-Out Species Sets (Mean ± SD, [Min–Max])

| Modality Scope | Runs | AUROC (Mean ± SD) | Unknown Flagged @90% Known Recall | Detector Reject Unknown (`!=known`) | Detector Strict `potential_unknown` | Known False-Flag Unknown | Forced-Guess Baseline Acc on Unknowns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Audio (`ESC-50` Proxy) | 4 | 0.965 ± 0.021 [0.932–0.990] | 90.2% ± 8.0% | 90.7% ± 6.0% | 75.6% ± 18.4% | 6.3% | **0.0%** (100% forced known) |
| Vision (`Caltech Camera Traps` only) | 4 | 0.838 ± 0.027 [0.794–0.865] | 42.3% ± 4.2% | 61.5% ± 13.4% | 34.0% ± 10.8% | 6.2% | **0.0%** (100% forced known) |

## Per-Run Held-Out Species Breakdown

| Run ID | Modality | Withheld Species | n (Known / Unk / Noise) | AUROC [95% CI] | Flag @90% Known Recall | Detector `!=known` / `potential_unknown` | Known False Flag | Forced-Guess Unk Acc | Flag |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `audio_set_1_amphibian_ungulate_insect` | audio | `frog, sheep, insects` | 92 / 110 / 61 | 0.975 [0.957, 0.990] | 93.6% | 91.8% / 56.4% | 5.4% | 0.0% (110 forced) | n>=30 ok |
| `audio_set_2_avian_clade` | audio | `bird, crow, rooster` | 84 / 37 / 61 | 0.960 [0.922, 0.988] | 89.2% | 86.5% / 86.5% | 7.1% | 0.0% (37 forced) | n>=30 ok |
| `audio_set_3_livestock_galliform` | audio | `cow, pig, hen` | 89 / 32 / 61 | 0.932 [0.888, 0.968] | 78.1% | 84.4% / 59.4% | 7.9% | 0.0% (32 forced) | n>=30 ok |
| `audio_set_4_carnivores_cow` | audio | `cat, dog, cow` | 85 / 36 / 61 | 0.990 [0.975, 1.000] | 100.0% | 100.0% / 100.0% | 4.7% | 0.0% (36 forced) | n>=30 ok |
| `vision_set_1_mesocarnivores` | image | `bobcat, skunk, fox` | 117 / 39 / 46 | 0.853 [0.793, 0.913] | 38.5% | 71.8% / 46.2% | 6.8% | 0.0% (39 forced) | n>=30 ok |
| `vision_set_2_prey_avian` | image | `bird, squirrel, rabbit` | 117 / 39 / 46 | 0.865 [0.806, 0.918] | 48.7% | 76.9% / 30.8% | 4.3% | 0.0% (39 forced) | n>=30 ok |
| `vision_set_3_wild_medium_large` | image | `coyote, deer, opossum` | 117 / 39 / 46 | 0.840 [0.780, 0.896] | 43.6% | 53.8% / 41.0% | 9.4% | 0.0% (39 forced) | n>=30 ok |
| `vision_set_4_procyonid_domestic` | image | `raccoon, cat, dog` | 117 / 39 / 46 | 0.794 [0.717, 0.857] | 38.5% | 43.6% / 17.9% | 4.3% | 0.0% (39 forced) | n>=30 ok |

## Nilgiris / Western Ghats CC Extension (Separate Non-Camera-Trap Field Data)

| Extension Subset | Style Tag | n (Known / Ext) | AUROC vs Proxy Known | Note |
|---|---|---:|---:|---|
| `nilgiris_audio_inat` | `audio_field_recording` (`is_camera_trap=False`) | 121 / 8 | 0.798 | low-n, indicative; excluded from camera-trap claims |
| `nilgiris_field_photo_inat_NON_CAMERA_TRAP` | `naturalist_field_photo` (`is_camera_trap=False`) | 156 / 18 | 0.988 | low-n, indicative; excluded from camera-trap claims |
