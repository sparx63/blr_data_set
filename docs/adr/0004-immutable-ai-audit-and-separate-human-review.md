# ADR 0004: Immutable AI Audit Trail Separate from Append-Only Human Reviews

## Status
Accepted (Stage U4 & Hardening).

## Context
Ecologists reviewing `potential_unknown` candidates must confirm, reject, or correct predictions without corrupting the baseline AI evidence, model version, or reproducibility metrics.

## Decision
Store AI inference audit snapshots in append-only `outputs/audit_trail.jsonl` and keep human review actions completely isolated in `outputs/reviews_store.jsonl` protected by `threading.Lock()` (`src/review/store.py`). `app/server.py` never mutates `_PREDICTIONS_CACHE` and merges `review_status` cleanly per request, returning `ai_output_mutated: false` in `/api/observations/{id}/history`. Added optional `REVIEW_TOKEN` (`hmac.compare_digest`) + `/api/reviews/export` for Render ephemeral storage.

## Consequences
- Preserves full scientific provenance; free-tier ephemeral restart resets are clearly surfaced in `/api/review/queue` and `SECURITY.md`.
