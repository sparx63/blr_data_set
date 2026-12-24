"""Budget-guarded Adaption SDK wrapper with retries, usage logging, and offline/skipped fallback."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.config_loader import DEFAULT_ROOT, AppConfig


class AdaptionClient:
    """Thin wrapper around the `adaption` SDK with logging, retries, and graceful fallback."""

    def __init__(
        self,
        cfg: AppConfig,
        root: Path = DEFAULT_ROOT,
        dry_run: bool = False,
        env_path: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.root = Path(root)
        self.dry_run = bool(dry_run or cfg.integrations.adaption.dry_run)
        load_dotenv(env_path or (self.root / ".env"))
        self.api_key = os.getenv(cfg.integrations.adaption.api_key_env, "").strip()
        self.usage_log_path = cfg.paths.resolve(cfg.paths.adaption_usage_log_jsonl, self.root)
        self.credits_spent = 0.0
        self._sdk_client = None

    def _get_sdk_client(self):
        if self._sdk_client is not None:
            return self._sdk_client
        from adaption import Adaption

        self._sdk_client = Adaption(
            api_key=self.api_key,
            max_retries=self.cfg.integrations.adaption.max_retries,
        )
        return self._sdk_client

    def _log_event(
        self,
        *,
        operation: str,
        dataset_name: str,
        row_count: int,
        status: str,
        credits_used: float | None,
        result_id_or_link: str | None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "operation": operation,
            "dataset_name": dataset_name,
            "row_count": int(row_count),
            "status": status,
            "credits_used": credits_used,
            "result_id_or_link": result_id_or_link,
            "reason": reason,
        }
        self.usage_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.usage_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def _can_call_live(self) -> tuple[bool, str | None]:
        if self.dry_run:
            return False, "dry_run"
        if not self.api_key:
            return False, "missing_api_key"
        if not self.cfg.integrations.adaption.enabled:
            return False, "adaption_disabled_in_config"
        return True, None

    def _budget_ok(self, estimated_credits: float) -> bool:
        cap = float(self.cfg.integrations.adaption.max_credit_budget)
        return (self.credits_spent + float(estimated_credits or 0.0)) <= cap

    def run_operation(
        self,
        *,
        operation: str,
        dataset_name: str,
        row_count: int,
        fn: Callable[[Any], dict[str, Any]],
    ) -> dict[str, Any]:
        """Execute an Adaption SDK callable with retries, budget guard, and JSONL logging."""
        can_live, gate_reason = self._can_call_live()
        if not can_live:
            status = "dry_run" if gate_reason == "dry_run" else "skipped"
            self._log_event(
                operation=operation,
                dataset_name=dataset_name,
                row_count=row_count,
                status=status,
                credits_used=0.0,
                result_id_or_link=None,
                reason=gate_reason,
            )
            return {
                "status": status,
                "reason": gate_reason,
                "credits_used": 0.0,
                "result_id_or_link": None,
                "data": None,
            }

        max_attempts = max(1, int(self.cfg.integrations.adaption.max_retries))
        base_delay = float(self.cfg.integrations.adaption.backoff_base_s)
        last_err = ""

        for attempt in range(max_attempts):
            try:
                sdk = self._get_sdk_client()
                res = fn(sdk)
                credits_val = res.get("credits_used")
                if credits_val is not None:
                    self.credits_spent += float(credits_val)
                res_id = res.get("result_id_or_link")
                status = str(res.get("status") or "succeeded")
                self._log_event(
                    operation=operation,
                    dataset_name=dataset_name,
                    row_count=row_count,
                    status=status,
                    credits_used=credits_val,
                    result_id_or_link=res_id,
                    reason=res.get("reason"),
                )
                return {
                    "status": status,
                    "reason": res.get("reason"),
                    "credits_used": credits_val,
                    "result_id_or_link": res_id,
                    "data": res.get("data"),
                }
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
                if attempt + 1 < max_attempts:
                    time.sleep(base_delay * (2**attempt))

        self._log_event(
            operation=operation,
            dataset_name=dataset_name,
            row_count=row_count,
            status="skipped",
            credits_used=0.0,
            result_id_or_link=None,
            reason=f"api_error: {last_err}",
        )
        return {
            "status": "skipped",
            "reason": f"api_error: {last_err}",
            "credits_used": 0.0,
            "result_id_or_link": None,
            "data": None,
        }

    def check_estimate_within_budget(self, estimated_credits: float) -> bool:
        return self._budget_ok(estimated_credits)
