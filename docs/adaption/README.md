# Adaption AI Web & SDK Evidence (`docs/adaption/`)

- **20 Dec Curation Dataset (`tn_nilgiris_duck_profiles`, `15` rows):** `https://adaptionlabs.ai/app/datasets/3c2ad452-09b2-458c-9f8c-2448fc8d7881` (`run_id`: `dataset-6c82b6a4-b3f8-4146-9478-4ee883aecc02-1797711805323`)
- **23 Dec Twist Batch Dataset (`twist_batch_cards`, `12` rows):** `https://adaptionlabs.ai/app/datasets/b7ea83f1-bdc2-4f29-8d10-b201bacb53fb`
- **Source of Truth Ledger:** [outputs/adaption_usage_log.jsonl](../../outputs/adaption_usage_log.jsonl) (`76` entries recorded, zero organizer/test rows uploaded).

## Recorded Quality Metrics (`outputs/adaption_quality.json`)
- **Completed Run (`2026-12-20T01:04:39Z`):** `eval_status = "succeeded"`, **`score_before = 4.0` (`Grade D`) -> `score_after = 7.7` (`Grade B`)**, **`improvement_percent = +92.5%`** — **recorded on 20 Dec in our usage log; the evaluation endpoint no longer returns it (`404` on `2026-12-23` re-query)**.
- **Account Dataset List (`2026-12-23`):** `client.datasets.list()` returns `12` account datasets including active `twist_batch_audit_12` / `b7ea83f1-bdc2-4f29-8d10-b201bacb53fb`.

## 24 Dec 2026 re-check
- Live `GET /api/adaption` returned HTTP `200` with the 20 Dec usage-log quality record and the note that the evaluation endpoint returned `404` on the 23 Dec re-query.
- `ADAPTION_API_KEY` was not available in the checking environment, so `datasets.get_evaluation` was not re-queried on 24 Dec.
- `https://adaptionlabs.ai/app` loaded and redirected to login. Unauthenticated opens of both dataset URLs showed “Page not found”.
- The four web-app screenshots listed in [CHECKLIST.md](./CHECKLIST.md) are still missing. None were fabricated.

## Manual Screenshot Checklist
Log into Adaption and capture the 4 web UI screenshots listed in [CHECKLIST.md](./CHECKLIST.md).
