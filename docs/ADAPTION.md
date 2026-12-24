# Adaption AI Integration Reference (Verified Capabilities & Limits)

**SDK Version Installed:** `adaption==0.21.0` (`[VERIFIED]` in `.venv` & `requirements.txt`, Apache-2.0)  
**Verified Against:** Cloned repositories `adaptionlabs/adaption-api-docs`, `adaptionlabs/adaption-python`, and `adaptionlabs/adaption-runbooks` (`[VERIFIED]`).

---

## 1. Free-Tier & SDK Verification Matrix

| Capability / SDK Call | Verified Behavior | Supported Formats / Column Types | Row Minimums & Caps | Credit & Rate-Limit Rules |
|---|---|---|---|---|
| **Auth & Retries** (`Adaption(api_key=...)`) | Reads `ADAPTION_API_KEY`; retries connection errors, `408`, `409`, `429` (RateLimitError), and `>=500` twice by default with exponential backoff `[VERIFIED]`. | Bearer API key (`pt_live_...`) from `adaptionlabs.ai/app/auth` `[VERIFIED]`. | N/A | Exact numeric RPS limit is not published in `adaption-api-docs` (`[UNVERIFIED]`); `429` triggers when launching too many jobs in a short window (`mcp.mdx`) `[VERIFIED]`. |
| **Datasets Ingest** (`datasets.upload_file`, `datasets.create`, `datasets.download`) | Uploads local CSV/JSON/JSONL/Parquet (direct) or PDF/DOCX/PPTX/XLSX/HTML/TXT/ZIP (requires `launch_preprocessing` Forge extraction); exports CSV/JSON/JSONL/Parquet (`.tar.gz`) `[VERIFIED]`. | `prompt`, `completion`, `chat`, `context` (list), `universal_prompt`, `image` (`bytes`, `hf_struct`, `url`, `file_reference`) `[VERIFIED]`. **Audio is NOT a supported column type** (`[VERIFIED]` across `dataset_adapt_params.py` & `models.mdx`). | Document extraction reserves credits per page (`get_preprocessing_credits`) `[VERIFIED]`. | Upload & `estimate=True` checks cost 0 run credits `[VERIFIED]`. |
| **Adaptive Data** (`datasets.adapt`) | Applies `deduplication`, `prompt_rephrase`, `reasoning_traces`, `brand_controls` (`length`, `safety_categories`, `hallucination_mitigation`, `blueprint`), `translate`/`localize` (242 languages), and `expand` `[VERIFIED]`. | Text (`instruction_dataset`, `preference_pairs`) + optional `image` column `[VERIFIED]`. `hallucination_mitigation` applies to **text datasets only**; `expand` returns `400` if dataset has image context `[VERIFIED]`. | No hard 1,000-row floor for `adapt` itself; `job_specification.max_rows` caps sample size `[VERIFIED]`. | `estimate=True` quotes `estimatedCreditsConsumed` without spending `[VERIFIED]`. Multimodal (`image` in `context`) bills **10 credits / 100 output rows** (`creditMultiplier=10`); `expand` bills **1 credit / 100 rows** `[VERIFIED]`. |
| **Invent** (`datasets.invent`) | Generates synthetic `instruction_dataset` or `preference_pairs` rows from `dataset_prompt` and/or `domains`/`subdomains` (`invent_domains()`) `[VERIFIED]`. | Text prompt/completion or preference pairs (`enhanced_prompt`, `enhanced_completion`) `[VERIFIED]`. | **Free plan cap: 5,000 `rows` per request** (Builder: 50,000; Enterprise: 500,000) `[VERIFIED]`. | Supports `estimate=True` + `idempotency_key`; `translate`/`localize` rows don't count toward the 5,000 `rows` cap but are billed `[VERIFIED]`. |
| **Expand / Augment** (`datasets.augment`) | Retrieves `domain_rows` / `general_rows` or generates `similar_rows` in the style of the uploaded dataset `[VERIFIED]`. | **Text datasets only** — does not support image datasets `[VERIFIED]`. | `>= 1` row count (`similar_rows` may be capped by plan) `[VERIFIED]`. | Billed per retrieved/generated row (`1 credit / 100 rows` rounded up); supports `estimate=True` `[VERIFIED]`. |
| **Evaluation** (`datasets.get_evaluation`, `datasets.custom_evals`) | Built-in `get_evaluation` returns `score_before`, `score_after` (0–10), `grade_before/after` (A–E), `improvement_percent`; `custom_evals.create(judge_prompt=...)` scores original vs adapted pairs on a sample `[VERIFIED]`. | Evaluates uploaded/adapted datasets (`dataset_id`) `[VERIFIED]`. | Scores a sample (`scored_rows`) rather than requiring 1,000+ rows `[VERIFIED]`. | Runs async (`pending -> running -> succeeded/failed/skipped`) `[VERIFIED]`. |
| **AutoScientist** (`autoscientist.create`) | Automated iterative SFT / DPO LoRA & full fine-tuning (`Qwen`, `Gemma`, `Llama`, `Mistral`, `NVIDIA`) `[VERIFIED]`. | Text or text+image (except image datasets cannot use `augmentation_*_rows` and opting `image` into `context` disqualifies finetuning) `[VERIFIED]`. | **Min 1,000 rows** for SFT (`instruction`); **12,000 pairs** for DPO (`alignment`); **10,000 rows** for ≥26B/35B models `[VERIFIED]`. | Monthly free credit balance is not published numerically in `adaption-api-docs` (`[UNVERIFIED]`); AutoScientist jobs consume significantly more credits than small `adapt`/`custom_evals` runs (`[DECISION]`). |
| **Hosted Responses** (`responses.create`, `chat.completions.create`) | Hosted OpenAI-compatible & Responses API inference (`gemma-4-26b-a4b-it`, `qwen4-35b-a3b`, `glm-5.3-flash`, etc.) `[VERIFIED]`. | `Text` and `Text, image` (`models.mdx`) `[VERIFIED]`. | Single-turn / batch prompts `[VERIFIED]`. | Billed per 1M input/output tokens in credits (e.g. `qwen4-35b-a3b` `0.06` in / `0.36` out credits per 1M tokens) `[VERIFIED]`. |

---

## 2. How Beyond the Canopy v2 Uses Adaption (`[DECISION]`)

1. **`src/adaption/client.py` (Budget-Guarded Wrapper):**
   - Loads `ADAPTION_API_KEY` from `.env`, supports `--dry-run` and automatic `skipped` fallback when the key is absent or API calls fail (pipeline never crashes).
   - Appends every operation (`timestamp`, `operation`, `dataset_name`, `row_count`, `status`, `credits_used`, `result_id_or_link`, `mode`) to `outputs/adaption_usage_log.jsonl`.
   - Enforces a local **10% free-credit budget guard** via `estimate=True` pre-flight quotes before running live dataset jobs (`integrations.adaption.max_credit_budget` / `max_free_credit_fraction: 0.10`).
2. **`src/adaption/curate.py` (Catalog Curation):**
   - Builds grounded Nilgiris species-habitat-season prompt/completion cards from `catalog/data/` (`SoIB_2026_Tamil_Nadu_v0.csv`, `CamTrapAsia_Traits_20231031.csv`, `western_ghats_mammals/occurrence.txt`, `modis_nilgiris_ndvi_evi.csv`).
   - Runs `upload_file` -> `datasets.adapt` (`deduplication=True`, `hallucination_mitigation=True`, `blueprint=...`) -> `datasets.get_evaluation`, saving before/after quality metrics to `outputs/adaption_quality.json` (with deterministic offline deduplication & summary fallback when skipped/dry-run).
3. **`src/adaption/adapt_schema.py` (12th-Hour Twist Schema & Alias Adaptation):**
   - Reads `outputs/data_profile.json` (unmapped table columns + unseen label distribution) and uses `responses.create` (with structured JSON output) or deterministic heuristic fallback to propose `column_mapping` & `taxonomy_aliases` additions into `configs/taxonomy_aliases_proposed.yaml` for human review before merging into `configs/taxonomy_aliases.yaml`.
4. **`src/adaption/audit_explanations.py` (Explanation Grounding Audit):**
   - Evaluates generated observation explanations against strict scientific rules (e.g., *no satellite thermal/LST/NDVI animal detection claims; no forced species names on `potential_unknown` or `noise`*) via `datasets.custom_evals.create` (when live `dataset_id` is available) or local deterministic rule + `responses.create` judge, reporting pass rate and flagged violations.
5. **`src/adaption/synthetic.py` (Supported-Modality Edge Cases Only):**
   - **Strictly respects verified modality limits:** generates **text/metadata edge cases only** (short ambiguous text field notes, blurred/night-IR camera-trap metadata descriptions) — **never** fabricates audio waveforms (`audio` is unsupported by Adaption).
   - Every row is explicitly tagged `is_synthetic: true` and `source_dataset: "SYNTHETIC_ADAPTION_EDGE"`, and `assign_splits` / safety checks ensure **zero synthetic rows ever enter `test_known`, `test_unknown`, or `test_noise`**.

---

## 3. Live Connection & Curation Log (`outputs/adaption_usage_log.jsonl`)
- **Key Check (`python -m scripts.check_keys`):**
  - `ADAPTION_API_KEY`: `OK` (`credits: not_reported_by_sdk_0.21.0`)
  - `XENO_CANTO_API_KEY`: `OK`
  - `ELEVENLABS_API_KEY`: `INVALID` (`http_status=401`)
- **Live Curation Run (`2026-12-20T01:04:39Z`, `datasets.upload_file` + `datasets.adapt` on `15` Nilgiris cards):**
  - **Dataset ID:** `3c2ad452-09b2-458c-9f8c-2448fc8d7881` (`run_id`: `dataset-6c82b6a4-b3f8-4146-9478-4ee883aecc02-1797711805323`)
  - **Row Count:** `15` (under 5% credit cap)
  - **Status:** `live_succeeded` — **recorded on 20 Dec in our usage log (`score_before`: `4.0` Grade `D` -> `score_after`: `7.7` Grade `B`, `improvement_percent`: `+92.5%`); the evaluation endpoint no longer returns it (`404` on re-query `2026-12-23`)**. Live `GET /api/adaption` on 24 Dec 2026 still served this usage-log record. A 24 Dec evaluation re-query was not possible without `ADAPTION_API_KEY`. Live Mithul-account screenshots are now in `docs/adaption/EVIDENCE.md`. That dashboard list did not show dataset `3c2ad452-09b2-458c-9f8c-2448fc8d7881`.
  - **URL:** `https://adaptionlabs.ai/app/datasets/3c2ad452-09b2-458c-9f8c-2448fc8d7881`
- **Live Twist Batch Curation (`2026-12-23T08:29:51Z`, `12` rows):**
  - **Latest Twist Dataset ID:** `b7ea83f1-bdc2-4f29-8d10-b201bacb53fb` (`twist_batch_cards`, `succeeded`; prior logged runs: `29744ea6-5829-443d-82a3-0965807f6b3d`, `499be79c-a02a-47b6-a017-8a096354c159`, `b824059f-f2bc-41f5-9db3-1ff9065686bc`, `414df483-f458-43d9-b111-0e9614af9896`, `3dd25e36-1d8a-4e28-b95b-2bc10212264e`, `6e5e0708-cb91-45a2-a47d-a5543ef9cfbd`, `b24a4835-9557-4c05-b737-938090cf896b`, `c1424cf4-007b-474a-ac16-a2f23b543e52`, `4f3b694f-60e8-4b83-ad9e-7f15ca9ecb40`).
