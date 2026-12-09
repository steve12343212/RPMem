"""Audit probe / training references for natural-language contract violations.

Usage examples:
  python -m rpmem.training.corpus.audit_references \\
      --inputs data/rpmem/.../probes.parquet --format probes

  python -m rpmem.training.corpus.audit_references \\
      --inputs data/rpmem/.../train.jsonl --format training
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from rpmem.training.corpus.build import _expand_paths, _iter_rows
from rpmem.training.corpus.reference_contract import (
    validate_probe_reference,
    validate_training_responses,
)
from rpmem.training.corpus.schema import CanonicalSession


def _classify_reason(reason: str) -> str:
    lowered = reason.casefold()
    if "empty" in lowered:
        return "empty"
    if "placeholder" in lowered:
        return "placeholder"
    if "event id" in lowered:
        return "bare_event_id"
    if "answerable probe requires evidence" in lowered:
        return "missing_evidence"
    if "unanswerable" in lowered and "evidence" in lowered:
        return "unanswerable_with_evidence"
    return "other"


def audit_probe_rows(paths: list[Path]) -> dict[str, Any]:
    totals = Counter()
    by_source = Counter()
    by_probe_type = Counter()
    by_reason = Counter()
    examples: list[dict[str, Any]] = []

    for path in paths:
        for row in _iter_rows(path, 1024):
            session = CanonicalSession.from_dict(row)
            event_ids = [event.id for event in session.events]
            totals["sessions"] += 1
            for probe in session.probes:
                totals["probes"] += 1
                violation = validate_probe_reference(probe, event_ids=event_ids)
                if violation is None:
                    totals["ok"] += 1
                    continue
                totals["invalid"] += 1
                reason_key = _classify_reason(violation.reason)
                by_reason[reason_key] += 1
                by_source[session.source] += 1
                by_probe_type[probe.probe_type] += 1
                if len(examples) < 40:
                    examples.append(
                        {
                            "session_id": session.session_id,
                            "source": session.source,
                            "probe_id": probe.id,
                            "probe_type": probe.probe_type,
                            "prompt": probe.prompt,
                            "reference": probe.reference,
                            "answerable": probe.answerable,
                            "evidence_event_ids": list(probe.evidence_event_ids),
                            "reason": violation.reason,
                        }
                    )
    return {
        "format": "probes",
        "totals": dict(totals),
        "by_reason": dict(by_reason),
        "by_source": dict(by_source),
        "by_probe_type": dict(by_probe_type),
        "examples": examples,
    }


def audit_training_rows(paths: list[Path]) -> dict[str, Any]:
    totals = Counter()
    by_reason = Counter()
    examples: list[dict[str, Any]] = []

    for path in paths:
        for index, row in enumerate(_iter_rows(path, 1024)):
            totals["samples"] += 1
            errors = validate_training_responses(row, sample_index=index)
            if not errors:
                totals["ok"] += 1
                continue
            totals["invalid_samples"] += 1
            totals["invalid_responses"] += len(errors)
            for error in errors:
                if "placeholder" in error:
                    by_reason["placeholder"] += 1
                elif "event ID" in error or "event id" in error.casefold():
                    by_reason["bare_event_id"] += 1
                elif "empty" in error.casefold():
                    by_reason["empty"] += 1
                else:
                    by_reason["other"] += 1
            if len(examples) < 40:
                examples.append(
                    {
                        "path": str(path),
                        "sample_index": index,
                        "session_id": row.get("session_id"),
                        "errors": errors[:5],
                        "responses": row.get("responses") or row.get("response"),
                    }
                )
    return {
        "format": "training",
        "totals": dict(totals),
        "by_reason": dict(by_reason),
        "examples": examples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit natural-language reference contract violations"
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument(
        "--format",
        choices=("probes", "training", "auto"),
        default="auto",
        help="probes=session shards with probes[]; training=jsonl with responses[]",
    )
    parser.add_argument("--relative-to", default=".")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    paths = _expand_paths(args.inputs, Path(args.relative_to).expanduser().resolve())
    fmt = args.format
    if fmt == "auto":
        sample = next(iter(_iter_rows(paths[0], 1)), None)
        if sample is None:
            raise SystemExit(f"no rows in {paths[0]}")
        if "responses" in sample or "response" in sample:
            fmt = "training"
        else:
            fmt = "probes"

    report = (
        audit_training_rows(paths) if fmt == "training" else audit_probe_rows(paths)
    )
    report["inputs"] = [str(path) for path in paths]
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text)
    invalid = report["totals"].get("invalid") or report["totals"].get(
        "invalid_samples", 0
    )
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
