#!/usr/bin/env python3
"""Export live FastAPI OpenAPI 3.x specification to docs/openapi.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.server import app


def main() -> None:
    out_path = ROOT / "docs" / "openapi.json"
    schema = app.openapi()
    out_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(json.dumps({"openapi_path": str(out_path), "paths_count": len(schema.get("paths") or {})}, indent=2))


if __name__ == "__main__":
    main()
