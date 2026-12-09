"""Isolate probes whose reference violates the NL contract.

Writes:
  - valid shard(s) with only contract-passing probes (optional; default off
    for train rebuilds — prefer regenerate then rebuild)
  - a failures JSONL with full session context + violation reason

Does NOT rewrite ``"e1"`` into the cited event body. Regeneration must answer
the prompt from evidence content via generate_probes (or a dedicated repair
pass), then re-run hard validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rpmem.training.corpus.build import _expand_paths, _iter_rows
from rpmem.training.corpus.reference_contract import (
    REFERENCE_RETRY_FEEDBACK,
    validate_probe_reference,
)
from rpmem.training.corpus.schema import CanonicalSession
from rpmem.training.corpus.shards import write_json_atomic


def isolate_session(session: CanonicalSession) -> tuple[CanonicalSession | None, dict[str, Any] | None]:
    event_ids = [event.id for event in session.events]
    valid_probes = []
    invalid: list[dict[str, Any]] = []
    for probe in session.probes:
        violation = validate_probe_reference(probe, event_ids=event_ids)
        if violation is None:
            valid_probes.append(probe)
            continue
        invalid.append(
            {
                "probe": probe.to_dict(),
                "reason": violation.reason,
                "retry_feedback": REFERENCE_RETRY_FEEDBACK,
            }
        )
    failure_row = None
    if invalid:
        failure_row = {
            "session_id": session.session_id,
            "source": session.source,
            "domain": session.domain,
            "events": [event.to_dict() for event in session.events],
            "valid_probe_count": len(valid_probes),
            "invalid_probes": invalid,
            "note": (
                "Do not replace bare event-ID references with full event text. "
                "Regenerate natural-language answers grounded in cited events."
            ),
        }
    if not valid_probes and not session.probes:
        return session, failure_row
    if not valid_probes:
        return None, failure_row
    kept = CanonicalSession(
        session_id=session.session_id,
        source=session.source,
        domain=session.domain,
        events=session.events,
        memory_atoms=session.memory_atoms,
        probes=tuple(valid_probes),
        provenance=session.provenance,
        metadata={
            **session.metadata,
            "reference_contract_isolated": bool(invalid),
            "reference_contract_dropped_probes": len(invalid),
        },
    )
    return kept, failure_row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Isolate invalid NL references without rewriting them to event text"
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--failures-out", type=Path, required=True)
    parser.add_argument(
        "--valid-out",
        type=Path,
        default=None,
        help="Optional JSONL of sessions with only valid probes kept",
    )
    parser.add_argument("--relative-to", default=".")
    args = parser.parse_args(argv)

    paths = _expand_paths(args.inputs, Path(args.relative_to).expanduser().resolve())
    args.failures_out.parent.mkdir(parents=True, exist_ok=True)
    if args.valid_out is not None:
        args.valid_out.parent.mkdir(parents=True, exist_ok=True)

    n_sessions = n_invalid_sessions = n_invalid_probes = 0
    failure_lines: list[str] = []
    valid_lines: list[str] = []

    for path in paths:
        for row in _iter_rows(path, 1024):
            session = CanonicalSession.from_dict(row)
            n_sessions += 1
            kept, failure = isolate_session(session)
            if failure is not None:
                n_invalid_sessions += 1
                n_invalid_probes += len(failure["invalid_probes"])
                failure_lines.append(json.dumps(failure, ensure_ascii=False))
            if args.valid_out is not None and kept is not None:
                valid_lines.append(
                    json.dumps(kept.to_dict(), ensure_ascii=False)
                )

    write_json_atomic(
        args.failures_out,
        "\n".join(failure_lines) + ("\n" if failure_lines else ""),
    )
    if args.valid_out is not None:
        write_json_atomic(
            args.valid_out,
            "\n".join(valid_lines) + ("\n" if valid_lines else ""),
        )

    summary = {
        "sessions": n_sessions,
        "invalid_sessions": n_invalid_sessions,
        "invalid_probes": n_invalid_probes,
        "failures_out": str(args.failures_out),
        "valid_out": str(args.valid_out) if args.valid_out else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if n_invalid_probes else 0


if __name__ == "__main__":
    raise SystemExit(main())
