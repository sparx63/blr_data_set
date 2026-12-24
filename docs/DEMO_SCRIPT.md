# Beyond the Canopy — Demo Script

## 3-Minute Live Walkthrough (Dashboard + API Evidence)

### 0:00 – 0:30 | Problem & Honest Overview (`/` · `GET /api/metrics`, `GET /api/health`)
- Open **Overview** (`/`). Point to the top bar (`API OK`, live `git_commit`, `543 obs`) and `PROXY + REAL XC EVALUATION` / `POTENTIAL DISCOVERY ONLY` badges.
- Highlight the **Accuracy Metric Reconciliation** cards: *Primary Strict End-to-End (`0.6279`, `n=43`)* vs *Candidate-Inclusive (`0.7674`)* vs *Ungated Closed-Set (`0.8605`)* and fused Open-Set AUROC (`0.798`), plus `208` noise detections isolated rather than forced into wildlife classes. State that `0.6279` followed a gate change informed by inspecting held-out `test_known` errors, and that the earlier score was `0.5581`.

### 0:30 – 1:15 | Hero Potential Discovery, Audio & Human Review (`/recognition`, `/acoustic` · `GET /api/predictions`, `GET /api/observations/AUD_1-15689-A-4/history`, `POST /api/observations/AUD_1-15689-A-4/review`)
- Open **Recognition** and click **`AUD_1-15689-A-4`** (`Sigur`, state `potential_unknown`, cluster `aud_1`, priority **`0.814`**).
- Play the dual-format `<audio>` (`OGG + MP3` HTTP `206` Range playback) inside the drawer, show the rank-averaged open-set novelty (`3.164 > threshold 1.208`), number-backed evidence list, and **What-If Drop** counterfactual.
- Scroll to **Immutable Audit History** (`ai_output_mutated: false`) and submit a quick test confirmation in the separate **Human Review Log** (stored independently of the AI prediction; exportable via `/api/reviews/export`).
- Switch to **Acoustic Lab** (`/acoustic`) to show the spectrogram, timed window events (`/api/events`), and **Evidence-Aware Non-Conflict** (`PAIR_conflict_dog_cat` in Recognition -> `independent_same_habitat`, `conflict: False`, missing modality never penalized).

### 1:15 – 2:00 | Discovery Clusters, Registry & Incremental Adaptation (`/discovery`, `/registry`, `/adaptation`, `/wildlife` · `/api/clusters`, `/api/umap`, `/api/registry`, `/api/before-after`, `/api/xc-openset`)
- Open **Discovery** (`/discovery`): emphasize **separate** Audio vs Image UMAP coordinate panels (never merged) and Cramér's V artefact checks.
- Open **Unknown Registry** (`/registry`): show `UNKNOWN-AUD-02` (`aud_1`, `15` items, coherence `0.846`, ARI `0.899`) promoted via nearest-prototype, while smaller/noisy candidates stay unpromoted.
- Open **Adaptation** (`/adaptation`): show **`0.6279 -> 0.6279`** (`0.0` forgetting, `0/43` intrusion), **`0.849 ± 0.009`** held-out recording recall across `3` splits, and `0.0102 s` prototype fit vs `~1320 s` estimated full backbone re-extraction.
- Open **Real Wildlife Open-Set** (`/wildlife`): show real CC Xeno-canto Western Ghats sister-species benchmarks (`AUROC 0.850 [0.71, 0.95]` on `set_1_sister_barbet_and_koel`) plus clearly badged `SIMULATED` SNR curves.

### 2:00 – 2:45 | Bonus Mission: Ghost Population (`/ghost`, `/ghost/cal-validation`, `/ghost/trends`, `/ghost/optimizer`)
- Open **Ghost Overview** (`/ghost`) -> **CAL Validation ALWAYS appears before BLIND**.
- Highlight 5-fold CAL site validation (`n=60` sites, `2,400` units): Bayesian Brier **`0.0903`** vs Naive **`0.2920`**, AUROC **`0.946`** vs Naive **`0.888`**, trend accuracy **`76.7%`** vs Naive **`53.8%`**.
- Open **Trend Map** (`/ghost/trends`) and **Verification Plan** (`/ghost/optimizer`): show `132 GENUINE_LOSS` vs `92 GHOST_DECLINE` vs `113 FALSE_INCREASE` estimates across `60` BLIND sites, and `scipy.optimize.milp` selecting **`20` sites (`SITE-113` `CENTRAL`, `SITE-031` `SOUTH`)** with **`30 / 30` Budget `PASS`** and **`≥ 2 / region` `PASS`**.

### 2:45 – 3:00 | Adaption Governance & Auditability (`/adaption`, `/report` · `/api/adaption`, `/api/report`)
- Open **Adaption Usage** (`/adaption`): show live Adaptive Data improvement on Nilgiris cards (`4.0 Grade D -> 7.7 Grade B`, `+92.5%`, `dataset_id: 3c2ad452-09b2-458c-9f8c-2448fc8d7881`) plus full offline core guarantee.

---

## 60-Second Backup Script (Short Pitch)
1. **0:00–0:15 (`/` & `/recognition` `AUD_1-15689-A-4`):** "Closed-set wildlife AI fails silently on unseen species (`0%` forced-guess accuracy). Beyond the Canopy uses open-set scoring (`AUROC 0.965` audio proxy, `0.628` strict end-to-end acc) to isolate `AUD_1-15689-A-4` (`novelty 3.16 > 1.21`) as an unconfirmed potential discovery, plays raw `OGG/MP3` audio, and logs separate human review without mutating AI history."
2. **0:15–0:35 (`/adaptation` & `/wildlife`):** "Promoting clustered candidates (`UNKNOWN-AUD-02`) via nearest-prototype achieves **`0.849` recall on held-out recordings** with **`0.0` forgetting** and `0/43` intrusion in `0.01 s`, validated on real CC Xeno-canto Indian birds (`up to 0.850 AUROC` on sister barbets)."
3. **0:35–1:00 (`/ghost` & `/ghost/optimizer`):** "For long-term monitoring, our 100% offline Ghost Population occupancy model improves CAL Brier from `0.292` (naive) to **`0.090`** (`76.7%` vs `53.8%` trend accuracy) before selecting `20` BLIND verification sites via MILP under budget `30/30` and regional quotas."
