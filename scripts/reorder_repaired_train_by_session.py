#!/usr/bin/env python3
"""Rewrite repaired train.jsonl into the original backup session order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--repaired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    by_id: dict[str, dict] = {}
    with args.repaired.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            sid = str(row["session_id"])
            if sid in by_id:
                raise SystemExit(f"duplicate session_id in repaired file: {sid}")
            by_id[sid] = row

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = missing = 0
    with args.backup.open(encoding="utf-8") as src, args.output.open(
        "w", encoding="utf-8"
    ) as dst:
        for line in src:
            old = json.loads(line)
            sid = str(old["session_id"])
            row = by_id.get(sid)
            if row is None:
                missing += 1
                continue
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    print(
        json.dumps(
            {
                "backup": str(args.backup),
                "repaired": str(args.repaired),
                "output": str(args.output),
                "written": written,
                "missing": missing,
                "repaired_unique": len(by_id),
            },
            indent=2,
        )
    )
    if missing or written != len(by_id):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
