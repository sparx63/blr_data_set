# ADR 0006: Offline-First Core Pipeline with Optional Adaption AI and TTS Integrations

## Status
Accepted (Stage 1, Adaption Scaffold, & PR #1 Hardening).

## Context
Hackathon judges require visible Adaption AI integration, while reliability rules forbid locking core offline ML inference or API serving to live external paid/rate-limited services.

## Decision
Isolate `ADAPTION_API_KEY` (`src/adaption/`) and `ELEVENLABS_API_KEY` (`/api/speak`) behind config flags and offline fallbacks (`skipped` log entries / Web Speech fallback), never trusting client-supplied arbitrary text in `/api/speak` and logging every Adaption operation to `outputs/adaption_usage_log.jsonl`.

## Consequences
- Offline execution runs cleanly with zero API keys (verified offline socket test for Ghost Population `55.14 s` and API tests passing without keys).
