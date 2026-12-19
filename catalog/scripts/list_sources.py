#!/usr/bin/env python3
"""Print catalogue sources filtered by classification axis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / "sources.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--life")
    parser.add_argument("--record-type")
    parser.add_argument("--scope")
    parser.add_argument("--season")
    parser.add_argument("--access")
    parser.add_argument("--storage")
    parser.add_argument("--query", default="")
    args = parser.parse_args()

    sources = json.loads(INDEX.read_text(encoding="utf-8"))["sources"]
    query = args.query.strip().lower()
    shown = 0
    for row in sources:
        if args.life and row["life"] != args.life:
            continue
        if args.record_type and row["record_type"] != args.record_type:
            continue
        if args.scope and row["scope"] != args.scope:
            continue
        if args.season and row["season"] != args.season:
            continue
        if args.access and row["access"] != args.access:
            continue
        if args.storage and row["storage"] != args.storage:
            continue
        hay = " ".join(str(row[key]) for key in row).lower()
        if query and query not in hay:
            continue
        print(f"{row['id']}\t{row['life']}\t{row['record_type']}\t{row['scope']}\t{row['season']}\t{row['storage']}\t{row['name']}")
        shown += 1
    print(f"{shown} sources")


if __name__ == "__main__":
    main()
