# Adaption AI Web App Visual Demo Script (`adaptionlabs.ai/app`)

Use this guide alongside `python -m src.adaption.run --step all` so judges can see every pipeline stage reproduced interactively in the **Adaption web app** (`https://adaptionlabs.ai/app`).

---

## Demo Beat 1 — Catalog Curation & Quality Lift (`curate.py`)

1. **CLI Pre-step:** Run `python -m src.adaption.run --step curate` (writes `outputs/adaption_curated_input.csv`, `outputs/adaption_quality.json`, and `outputs/adaption_usage_log.jsonl`).
2. **In `adaptionlabs.ai/app`:**
   - Open **Adaptive Data → Create Dataset → Upload local file**, select `outputs/adaption_curated_input.csv` (Nilgiris species/habitat/season rows built from `catalog/`).
   - On **Map Columns**, map `prompt -> prompt`, `completion -> completion`, `context -> context`.
   - Open **Data Evaluation** to view the baseline score/grade (0–10).
   - Under **Recipes**, toggle **Prompt Deduplication** + **Hallucination Mitigation**.
   - Under **Blueprint**, paste:
     > *You are an ecological field assistant for the Nilgiris Biosphere Reserve. Ground every statement in the supplied SoIB/CamTrapAsia/MODIS context. State explicitly that satellite LST/NDVI describes habitat only and never detects individual animals.*
   - On **Summary**, show the **Reduce Rows** slider + credit estimate, then launch (or open the completed dataset from the SDK run).
   - Open the **View** tab to show side-by-side `original_*` vs `enhanced_*` rows and the before/after quality score jump.
3. **Screenshot to Capture:**
   - `screenshot_1_adaption_curate_eval.png`: The **Data Evaluation** & **View** side-by-side comparison showing `score_before` vs `score_after` and Blueprint grounding.

---

## Demo Beat 2 — 12th-Hour Twist Schema & Alias Proposal (`adapt_schema.py`)

1. **CLI Pre-step:** Run `python -m src.adaption.run --step adapt` after running Stage 2 discovery (`outputs/data_profile.json`).
2. **In `adaptionlabs.ai/app`:**
   - Open **Inference Stacks / Playground** (or **Datasets → View** if inspecting the adapted schema prompt).
   - Show the raw unmapped columns / unseen species strings from `outputs/data_profile.json` mapped into `configs/taxonomy_aliases_proposed.yaml`, highlighting that **human review is required** before merging into `configs/taxonomy_aliases.yaml`.
3. **Screenshot to Capture:**
   - `screenshot_2_adaption_schema_proposals.png`: The proposed alias/column mapping output side-by-side with `configs/taxonomy_aliases_proposed.yaml`.

---

## Demo Beat 3 — Explanation Grounding & Custom Evals (`audit_explanations.py`)

1. **CLI Pre-step:** Run `python -m src.adaption.run --step audit` (produces `outputs/explanations_audit_input.csv` + `outputs/explanations_audit_report.json`).
2. **In `adaptionlabs.ai/app`:**
   - Open the uploaded explanation audit dataset → **Custom Evals → New Custom Eval**.
   - Set **Name:** `BeyondCanopy_Scientific_Grounding_v2` and **Judge Prompt:**
     > *Score 10 only if the explanation: (1) never claims satellite LST or NDVI detects individual animals, (2) never forces a species name when state is potential_unknown or noise, and (3) matches the habitat/evidence fields.*
   - Show `score_before` vs `score_after` and `scored_rows`.
3. **Screenshot to Capture:**
   - `screenshot_3_adaption_custom_eval.png`: The **Custom Evals** rubric card showing the judge prompt, `scored_rows`, and pass/improvement score.

---

## Demo Beat 4 — Synthetic Edge-Case Generation (`synthetic.py`)

1. **CLI Pre-step:** Run `python -m src.adaption.run --step synthetic` (or `--step all`), generating `data/clean/synthetic_edge_cases.csv` (text & camera-trap metadata edge cases only; `is_synthetic=True`, excluded from `test_*`).
2. **In `adaptionlabs.ai/app`:**
   - Open **Adaptive Data → Invent a Dataset**.
   - Paste **Dataset Prompt:**
     > *Short wildlife field-note prompts and degraded camera-trap metadata records (low-contrast night IR, partial occlusion, heavy wind/rain notes) for Nilgiris biodiversity triage, with conservative non-overclaiming responses.*
   - Set **Rows:** `50` (well under the `5,000` Free plan cap) and click **Estimate** first to show credit budgeting (`<= 10%` of free credits), then view rows.
3. **Screenshot to Capture:**
   - `screenshot_4_adaption_invent_estimate.png`: **Invent a Dataset** showing the prompt, `rows=50`, and the pre-launch credit estimate.
