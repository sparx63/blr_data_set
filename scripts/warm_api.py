"""Lightweight keep-alive utility for Render free tier (/api/health pinger)."""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime

import requests


def ping_once(url: str, timeout_s: float = 65.0) -> tuple[bool, int | None, dict | str]:
    endpoint = url.rstrip("/") + "/api/health"
    t0 = time.perf_counter()
    try:
        r = requests.get(endpoint, timeout=timeout_s)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if r.status_code == 200:
            data = r.json()
            return (
                True,
                r.status_code,
                {
                    "latency_ms": dt_ms,
                    "git_commit": data.get("git_commit"),
                    "data_run_id": data.get("data_run_id"),
                    "record_count": data.get("record_count"),
                },
            )
        return False, r.status_code, f"HTTP {r.status_code} ({dt_ms} ms): {r.text[:200]}"
    except requests.RequestException as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return False, None, f"{type(exc).__name__} ({dt_ms} ms): {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ping /api/health periodically to keep Render free tier warm.")
    parser.add_argument("--url", default="https://beyond-the-canopy.onrender.com", help="Deployed API base URL")
    parser.add_argument(
        "--interval-s", type=float, default=600.0, help="Seconds between keep-alive pings (default 600s)"
    )
    parser.add_argument("--max-pings", type=int, default=0, help="Stop after N pings (0 = run continuously)")
    parser.add_argument("--once", action="store_true", help="Single warm-up ping and exit (same as --max-pings 1)")
    args = parser.parse_args()

    max_pings = 1 if args.once else max(0, int(args.max_pings))
    count = 0
    while True:
        count += 1
        ok, code, info = ping_once(args.url)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        print(f"[{now}] ping #{count} ok={ok} status={code} -> {info}", flush=True)
        if max_pings and count >= max_pings:
            return 0 if ok else 1
        time.sleep(max(1.0, float(args.interval_s)))


if __name__ == "__main__":
    raise SystemExit(main())
