# ADR 0005: Strict CAL/BLIND Isolation in Hierarchical Ghost Population Occupancy

## Status
Accepted (Bonus Mission: The Ghost Population).

## Context
Raw detection counts confound ecological absence with survey effort, firmware upgrades, weather/noise, and false positives (`FALSE_INCREASE` / `GHOST_DECLINE`), and any leakage of `reference_occupancy` onto `BLIND` sites invalidates validation.

## Decision
Fit regularised logistic `p11`/`p10` detection covariates and habitat prior `psi0` **exclusively on `CAL` sites** (`assert_no_blind_ids`), freeze parameters + SHA-256 hash into `outputs/ghost/frozen_params.json`, validate `CAL` out-of-sample before showing any `BLIND` results (`0.09029` Bayes Brier vs `0.29202` naive), and solve field-audit selection (`budget <= 30`, `>= 2`/region) via deterministic `scipy.optimize.milp` (`src/ghost/`).

## Consequences
- Hypothesis tests verify `active_minutes == 0` is never treated as absence and `BLIND` IDs never reach fit functions.
- Epistemic limitation: 95% credible intervals covered `100%` of CAL units (conservative), and BLIND estimates cannot be verified without field audits.
