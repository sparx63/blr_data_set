# Beyond the Canopy — Automated Demo Walkthrough Video

- **File:** `docs/demo/beyond_the_canopy_walkthrough.mp4` (`1280x720`, H.264 MP4, `< 25 MB`)
- **Type & Disclosure:** **Automated headless browser screen walkthrough without voiceover narration** (`[VERIFIED]` recorded directly against the live production deployment `https://beyond-the-canopy-frontend-roan.vercel.app` connected to `https://beyond-the-canopy.onrender.com`).
- **Structure (follows `docs/DEMO_SCRIPT.md`):**
  1. **Overview (`/`)** — Live API health strip (`543` obs), decision state distribution, reconciled accuracy definitions (`0.6279` strict end-to-end vs `0.7674` candidate-inclusive vs `0.8605` ungated, `n=43`). `0.6279` is not an untouched test result: the audio gate change was informed by inspecting held-out `test_known` errors; the earlier score was `0.5581`.
  2. **Recognition & Observation Drawer (`/recognition`)** — `AUD_1-15689-A-4` (`potential_unknown`, cluster `aud_1`, priority `0.814`, novelty `3.164 > 1.208`), dual OGG+MP3 `<audio>`, number-backed evidence, immutable audit history (`ai_output_mutated: false`), separate human review panel, and `PAIR_conflict_dog_cat` non-conflict.
  3. **Acoustic Lab & Camera Traps (`/acoustic`, `/cameras`)** — Spectrogram + timed event intervals (`NO WAVEFORM SEPARATION`), MegaDetector bounding boxes & quality gates.
  4. **Discovery, Registry & Adaptation (`/discovery`, `/registry`, `/adaptation`, `/wildlife`)** — Separate audio vs image UMAP spaces, `UNKNOWN-AUD-02` promotion (`0.849 ± 0.009` 3-split held-out recall, `0.0` forgetting, `0/43` intrusion), real Xeno-canto sister-species AUROC (`up to 0.850 [0.71, 0.95]`) + `SIMULATED` stress probes.
  5. **Ghost Population (`/ghost`, `/ghost/cal-validation`, `/ghost/trends`, `/ghost/optimizer`)** — CAL validation displayed BEFORE BLIND (`Brier 0.09029` vs naive `0.29202`, `AUROC 0.94607`, trend accuracy `76.7%` vs `53.8%`), BLIND trend map, and `20`-site MILP plan (`30/30` budget PASS, `>=2`/region PASS).
  6. **Adaption AI Governance (`/adaption`)** — Live Adaptive Data score lift (`4.0 Grade D -> 7.7 Grade B`, `+92.5%`) and offline fallback guarantee.
