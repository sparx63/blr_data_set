#!/usr/bin/env python3
"""Safely verify .env API keys (ADAPTION_API_KEY, XENO_CANTO_API_KEY, ELEVENLABS_API_KEY).

Never prints or logs any secret value. Emits only OK / MISSING / INVALID (+ Adaption credit info if exposed).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from adaption import AdaptionError

ROOT = Path(__file__).resolve().parents[1]


def _redact(text: str, *secrets: str) -> str:
    out = str(text)
    for sec in secrets:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "***REDACTED***")
    return out


def check_adaption(key: str) -> dict[str, Any]:
    if not key:
        return {"status": "MISSING", "credits": None}
    try:
        from adaption import Adaption

        sdk = Adaption(api_key=key, max_retries=1)
        # Cheapest harmless read-only call: list(limit=1)
        ds_list = sdk.datasets.list(limit=1)
        credits_info: Any = None
        for attr in ("credits", "billing", "account", "usage", "user"):
            obj = getattr(sdk, attr, None)
            if obj is not None:
                for meth in ("get", "balance", "status", "me", "retrieve"):
                    fn = getattr(obj, meth, None)
                    if callable(fn):
                        try:
                            credits_info = fn()
                            break
                        except (AdaptionError, OSError, ValueError, TypeError):
                            pass
        # Check if SDK client exposes last response or account credits
        n_datasets = len(getattr(ds_list, "datasets", getattr(ds_list, "items", ds_list)) or [])
        return {
            "status": "OK",
            "datasets_visible": n_datasets,
            "credits": str(credits_info) if credits_info is not None else "not_reported_by_sdk_0.21.0",
        }
    except (AdaptionError, OSError, ValueError, TypeError) as exc:
        msg = _redact(f"{type(exc).__name__}: {str(exc)[:140]}", key)
        low = msg.lower()
        if any(tok in low for tok in ("401", "403", "unauthorized", "invalid", "authentication")):
            return {"status": "INVALID", "detail": msg}
        return {"status": "ERROR", "detail": msg}


def check_xeno_canto(key: str) -> dict[str, Any]:
    if not key:
        return {"status": "MISSING"}
    try:
        r = requests.get(
            "https://xeno-canto.org/api/3/recordings",
            params={"query": "cnt:India", "key": key, "per_page": 1},
            timeout=15,
        )
        if r.status_code == 200 and "recordings" in r.text:
            return {"status": "OK"}
        if r.status_code in {401, 403}:
            return {"status": "INVALID", "http_status": r.status_code}
        return {"status": "INVALID", "http_status": r.status_code}
    except requests.RequestException as exc:
        return {"status": "ERROR", "detail": _redact(repr(exc), key)}


def check_elevenlabs(key: str) -> dict[str, Any]:
    if not key:
        return {"status": "MISSING"}
    try:
        r = requests.get(
            "https://api.elevenlabs.io/v1/user",
            headers={"xi-api-key": key},
            timeout=15,
        )
        if r.status_code == 200:
            return {"status": "OK"}
        if r.status_code in {401, 403}:
            return {"status": "INVALID", "http_status": r.status_code}
        return {"status": "INVALID", "http_status": r.status_code}
    except requests.RequestException as exc:
        return {"status": "ERROR", "detail": _redact(repr(exc), key)}


def main() -> int:
    load_dotenv(ROOT / ".env", override=True)
    results = {
        "ADAPTION_API_KEY": check_adaption(os.getenv("ADAPTION_API_KEY", "").strip()),
        "XENO_CANTO_API_KEY": check_xeno_canto(os.getenv("XENO_CANTO_API_KEY", "").strip()),
        "ELEVENLABS_API_KEY": check_elevenlabs(os.getenv("ELEVENLABS_API_KEY", "").strip()),
    }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
