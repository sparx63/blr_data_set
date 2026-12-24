# The Ghost Population — Methodology, Equations, Assumptions & Limitations

**One-Command Offline Reproduction:**
```bash
python -m src.ghost.run --config configs/default.yaml
```
Runs 100% offline (`network=none`, `adaption_extra_enabled: false` by default) from `data/ghost_raw/*.csv` to `outputs/ghost/*.json` and appends trend classifications to `outputs/audit_trail.jsonl`.

---

## 1. Strict Split & Zero-Leakage Architecture
- **CAL (`60` sites: `20` CENTRAL, `20` NORTH, `20` SOUTH):** Sites present in `reference_occupancy.csv` (`2,400` site × species × wave binary occupancy ground truth labels). All fitting, covariate median computation, $p_{11}/p_{10}$ detection training, habitat prior estimation, cross-validation, threshold calibration, and parameter bootstrapping execute strictly on `CAL` with `assert_cal_only(...)` guards (`src/ghost/split.py`).
- **BLIND (`60` sites: `20` CENTRAL, `20` NORTH, `20` SOUTH):** Sites absent from `reference_occupancy.csv`. `CAL` outputs freeze into `outputs/ghost/frozen_params.json` stamped with a canonical **SHA-256 checksum**. BLIND inference loads and verifies only `frozen_params.json` and never joins or accesses `reference_occupancy.csv`.
- **Habitat Imputation:** Missing habitat cells (`44` cells across `42` rows) use within-site linear interpolation along `W0..W3`, with any fallback median computed exclusively from `CAL` rows and explicitly flagged via `*_imputed` / `any_habitat_imputed`.

---

## 2. Mathematical Formulation

### 2.1 Survey Detection Models ($p_{11}$ and $p_{10}$)
On usable CAL surveys (`active_minutes > 0`, non-missing `reported_detection`, `effort = clip(active_minutes / scheduled_minutes, 0, 1)`), conditioned on known CAL truth $z_{isw} \in \{0, 1\}$, we fit separate $L_2$-regularized logistic regressions (`C = 1.0`, standardized features):
$$p_{11}(x_{iswr}) = P(Y_{iswr} = 1 \mid Z_{isw} = 1, x_{iswr}) = \sigma\!\left(\beta_0^{(1)} + \beta^{(1)\top} x_{iswr}\right)$$
$$p_{10}(x_{iswr}) = P(Y_{iswr} = 1 \mid Z_{isw} = 0, x_{iswr}) = \sigma\!\left(\beta_0^{(0)} + \beta^{(0)\top} x_{iswr}\right)$$
where $x_{iswr}$ includes `effort`, `is_audio`, modality-specific suitability, `noise_index`, `obstruction_index`, `rain_index`, firmware indicator `firmware == F2`, time-of-day (`dawn`, `night`), and interactions (`audio × noise`, `camera × obstruction`, `effort × suitability`).
- **`model_score` Ablation Decision:** Empirically verified on CAL that `reported_detection = 1[model_score >= 0.55]` deterministically (`y=0` max score `0.5499`, `y=1` min score ~`0.55`, means `0.755` vs `0.752` across $z \in \{0,1\}$). Including raw `model_score` inside $p_{11}/p_{10}$ causes target leakage inside the Bayes likelihood ratio $p_{11}/p_{10}$; therefore it is excluded.

### 2.2 Habitat Occupancy Prior ($\psi_0$)
Fitted exclusively on `CAL` `(site, species, wave)` cells (`n = 2,400`):
$$\psi_0(h_{isw}) = \sigma\!\left(\gamma_0 + \gamma^\top h_{isw}\right)$$
using `canopy_fraction`, `fragmentation`, `disturbance_index`, `water_availability`, `elevation_m`, `initial_canopy`, `initial_isolation`, `wave`, `region`, species indicators, and guild–habitat interactions.

### 2.3 Bayesian Occupancy Posterior & Credible Intervals
Under the conditional independence assumption across usable surveys $r = 1 \dots R_{isw}$ given latent $Z_{isw}$:
$$\text{logit}\big(\psi_{\text{post}}(i,s,w)\big) = \text{logit}\big(\psi_0(h_{isw})\big) + \sum_{r=1}^{R_{isw}} \left[ y_r \log\frac{p_{11,r}}{p_{10,r}} + (1 - y_r)\log\frac{1 - p_{11,r}}{1 - p_{10,r}} \right]$$
Surveys with `active_minutes <= 0` contribute $0$ to the sum (never counted as absences). Parameter uncertainty is quantified via $B = 150$ **CAL site-cluster bootstrap resamples**, propagating $(\gamma^{(b)}, \beta^{(1,b)}, \beta^{(0,b)})$ through Bayes' rule to yield $[\psi_{\text{low}}, \psi_{\text{high}}]$ and posterior variance $\psi(1-\psi) + \text{Var}_b(\psi^{(b)})$.

### 2.4 Period Trends & Verification Value Function
Comparing `early = W0+W1` vs `late = W2+W3` (`\Delta\psi = \psi_{\text{late}} - \psi_{\text{early}}`) across 400 posterior + parameter bootstrap draws:
- `GENUINE_LOSS`: 95% CI strictly $< 0$ and $|\Delta\psi| \ge 0.05$ (carries flag `masked_by_false_positives` if naive detection rose $> +0.05$).
- `GENUINE_GAIN`: 95% CI strictly $> 0$ and $|\Delta\psi| \ge 0.05$.
- `GHOST_DECLINE`: CI straddles $0$, while naive raw rate dropped $< -0.05$.
- `FALSE_INCREASE`: CI straddles $0$, while naive raw rate rose $> +0.05$.
- `STABLE`: CI straddles $0$ and $|\Delta_{\text{naive}}| \le 0.05$; `insufficient_data` if $<3$ usable surveys in either period.

For `scipy.optimize.milp` (`budget <= 30`, $\ge 2$ sites per region), each candidate site $i$ receives posterior-only expected verification value:
$$\text{value}_i = \sum_{s} \text{conservation\_weight}_s \cdot \Big[ 0.70\, P(\Delta\psi_{is} < -0.05) + 0.15\,\min\big(1, 2\sigma(\Delta\psi_{is})\big) + 0.15\,\min\big(1, |\Delta_{\text{naive},is} - \Delta\psi_{is}|\big) \Big]$$
**Justification:** Directs field crews proportionally to conservation priority, expected true decline probability, decision-boundary uncertainty (value of information), and severe naive-vs-Bayesian disagreement where raw alerts mislead management.

---

## 3. Assumptions, Validation & What BLIND Can / Cannot Show
- **CAL Validation First & Conservatism:** `cal_validation` (`n=60` CAL sites, `2,400` units, 5-fold GroupKFold) is always reported before any BLIND estimate. Note that nominal 95% parameter-bootstrap credible intervals achieved **`100.0%` coverage on CAL units (`40/40` species×wave, `12/12` region×wave)** — these intervals are **conservative and wider than necessary** (`mean width = 0.1326`), likely reflecting regularization shrinkage + block bootstrap variance.
- **MILP vs Greedy & Random Baselines (`CAL pseudo-blind`):** On CAL (`cost <= 30`, `>= 2` sites/region), MILP achieved **`34.89%`** weighted true-loss capture (`18` sites, `60.0%` flagged-loss precision), **matching the greedy posterior baseline (`34.89%`, `18` sites, `60.0%` precision)** while clearly outperforming random feasible selection (`16.74%`).
- **Conditional Independence Check:** Tested empirically on all `2,400` CAL site × species × wave groups (mean `10.89` replicates/group): Pearson $\chi^2$ dispersion = `1.0815`, estimated intraclass residual correlation $\approx `0.0082` (`passes_practical_independence: true`). Note that subtle unmodeled overdispersion slightly widens residual variance relative to pure parameter bootstrap alone.
- **What BLIND Can Show:** Calibrated occupancy probability estimates $\psi \in [0, 1]$, 95% uncertainty bounds, regions/species with statistically credible occupancy shifts under CAL-verified detectability adjustments, and a constraint-optimal `<=30`-cost audit shortlist.
- **What BLIND Cannot Show (Cannot Be Verified):** Because `reference_occupancy` is withheld on BLIND, **BLIND results cannot be verified against truth** here — ground-truth occupancy, true site-level Brier/RMSE, and definitive causal proof (e.g., whether firmware, habitat, or survey noise *caused* a biological change rather than coinciding with it) cannot be established without executing the selected field-verification audits.
