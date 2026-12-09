#!/usr/bin/env python3
"""Export train/session rows as probe-free canonical JSONL for generate_probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_json_field(row: dict, key: str, default):
    value = row.get(key, default)
    if isinstance(value, str):
        if not value.strip():
            return default
        return json.loads(value)
    return value if value is not None else default


def to_canonical(row: dict) -> dict:
    events = _load_json_field(row, "events_json", [])
    if not isinstance(events, list) or not events:
        raise ValueError(f"session {row.get('session_id')}: missing events")
    provenance = _load_json_field(row, "provenance_json", {})
    metadata = _load_json_field(row, "metadata_json", {})
    if not isinstance(provenance, dict):
        provenance = {}
    if not isinstance(metadata, dict):
        metadata = {}
    return {
        "session_id": str(row["session_id"]),
        "source": str(row.get("source") or "unknown"),
        "domain": str(row.get("domain") or "conversation"),
        "events": events,
        "memory_atoms": [],
        "probes": [],
        "provenance": {
            **provenance,
            "external_api_allowed": bool(provenance.get("external_api_allowed", False)),
        },
        "metadata": {
            **metadata,
            "exported_for_probe_regen": True,
            "prior_probe_count": int(row.get("probe_count") or 0),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="train.jsonl with events_json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 = all")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.input.open(encoding="utf-8") as src, args.output.open(
        "w", encoding="utf-8"
    ) as dst:
        for index, line in enumerate(src):
            if index < args.offset:
                continue
            if args.limit and written >= args.limit:
                break
            row = json.loads(line)
            dst.write(json.dumps(to_canonical(row), ensure_ascii=False) + "\n")
            written += 1
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "written": written,
                "offset": args.offset,
                "limit": args.limit,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
