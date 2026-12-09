"""Natural-language reference contract for grounded probes.

`reference` must answer the prompt in natural language. Event IDs belong only
in `evidence_event_ids` for provenance / grounding, never as the answer itself.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

UNANSWERABLE_REFERENCE = (
    "The context does not contain the requested information."
)

# Keep in sync with generate_probes.SYSTEM_PROMPT guidance.
REFERENCE_CONTRACT_SUMMARY = (
    "reference must be a concise natural-language answer to the prompt, "
    "grounded in cited event content. Event IDs belong only in "
    "evidence_event_ids. Do not use bare event IDs, evidence lists, "
    'placeholders such as "...", or phrases like "see e1" as the answer.'
)

EVENT_ID_RE = re.compile(r"^e\d+$", re.IGNORECASE)
EVENT_ID_TOKEN_RE = re.compile(r"^e\d+$", re.IGNORECASE)
SEE_EVENT_RE = re.compile(
    r"^(see|refer(?:\s+to)?|参照|见|参见)\s*(event\s*)?e\d+\.?$",
    re.IGNORECASE,
)
PLACEHOLDER_REFS = {
    "",
    "...",
    "…",
    "n/a",
    "na",
    "none",
    "null",
    "todo",
    "tbd",
    "unknown",
    "assistant message",
    "user message",
    "system message",
    "tool message",
    "environment message",
}

REFERENCE_RETRY_FEEDBACK = (
    "The previous reference was an event ID or placeholder rather than an "
    "answer. Read the cited event content and answer the question in natural "
    "language. Keep event IDs only in evidence_event_ids."
)


@dataclass(frozen=True)
class ReferenceViolation:
    reason: str
    reference: str
    probe_id: str = ""
    prompt: str = ""

    def message(self, *, session_id: str = "") -> str:
        where = f"session {session_id}: " if session_id else ""
        probe = f"probe {self.probe_id}: " if self.probe_id else ""
        return (
            f"{where}{probe}invalid reference {self.reference!r}: {self.reason}"
        )


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.strip().split())


def _parse_event_id_list(value: str) -> list[str] | None:
    text = value.strip()
    if not text:
        return None
    if text.startswith("[") and text.endswith("]"):
        try:
            payload = json.loads(text.replace("'", '"'))
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, list) and payload:
            items = [str(item).strip() for item in payload]
            if all(EVENT_ID_TOKEN_RE.match(item) for item in items):
                return items
    # e0, e1 / e0 e1 / e0|e1
    parts = [part.strip() for part in re.split(r"[\s,;|/]+", text) if part.strip()]
    if len(parts) >= 2 and all(EVENT_ID_TOKEN_RE.match(part) for part in parts):
        return parts
    return None


def is_bare_event_id(reference: str) -> bool:
    return bool(EVENT_ID_RE.match(reference.strip()))


def looks_like_event_id_only_answer(
    reference: str,
    *,
    event_ids: Iterable[str] | None = None,
) -> bool:
    text = _normalize_whitespace(reference)
    if not text:
        return False
    if is_bare_event_id(text):
        return True
    if _parse_event_id_list(text) is not None:
        return True
    if SEE_EVENT_RE.match(text):
        return True
    known = {str(item).strip() for item in (event_ids or []) if str(item).strip()}
    if known and text in known:
        return True
    return False


def is_placeholder_reference(reference: str) -> bool:
    return _normalize_whitespace(reference).casefold() in PLACEHOLDER_REFS


def validate_reference_text(
    reference: Any,
    *,
    answerable: bool = True,
    event_ids: Sequence[str] | Iterable[str] | None = None,
    probe_id: str = "",
    prompt: str = "",
) -> ReferenceViolation | None:
    """Hard-rule validation for a single reference string."""

    text = "" if reference is None else str(reference)
    stripped = text.strip()
    if not stripped:
        return ReferenceViolation("empty reference", text, probe_id, prompt)
    if is_placeholder_reference(stripped):
        return ReferenceViolation(
            "placeholder reference is not an answer",
            stripped,
            probe_id,
            prompt,
        )
    if looks_like_event_id_only_answer(stripped, event_ids=event_ids):
        return ReferenceViolation(
            "event IDs must live in evidence_event_ids, not reference",
            stripped,
            probe_id,
            prompt,
        )
    # Unanswerable probes still need a natural-language statement.
    if not answerable and looks_like_event_id_only_answer(stripped, event_ids=event_ids):
        return ReferenceViolation(
            "unanswerable reference must be natural language, not an event ID",
            stripped,
            probe_id,
            prompt,
        )
    return None


def validate_probe_reference(
    probe: dict[str, Any] | Any,
    *,
    event_ids: Sequence[str] | Iterable[str] | None = None,
) -> ReferenceViolation | None:
    if isinstance(probe, dict):
        reference = probe.get("reference", "")
        answerable = bool(probe.get("answerable", True))
        probe_id = str(probe.get("id") or probe.get("probe_id") or "")
        prompt = str(probe.get("prompt") or "")
        evidence = probe.get("evidence_event_ids") or []
    else:
        reference = getattr(probe, "reference", "")
        answerable = bool(getattr(probe, "answerable", True))
        probe_id = str(getattr(probe, "id", "") or "")
        prompt = str(getattr(probe, "prompt", "") or "")
        evidence = getattr(probe, "evidence_event_ids", ()) or ()

    violation = validate_reference_text(
        reference,
        answerable=answerable,
        event_ids=event_ids,
        probe_id=probe_id,
        prompt=prompt,
    )
    if violation is not None:
        return violation

    evidence_list = [str(item).strip() for item in evidence if str(item).strip()]
    if answerable and not evidence_list:
        return ReferenceViolation(
            "answerable probe requires evidence_event_ids",
            str(reference),
            probe_id,
            prompt,
        )
    if (not answerable) and evidence_list:
        return ReferenceViolation(
            "unanswerable probe must use an empty evidence list",
            str(reference),
            probe_id,
            prompt,
        )
    return None


def assert_valid_probe_reference(
    probe: dict[str, Any] | Any,
    *,
    event_ids: Sequence[str] | Iterable[str] | None = None,
    session_id: str = "",
) -> None:
    violation = validate_probe_reference(probe, event_ids=event_ids)
    if violation is not None:
        raise ValueError(violation.message(session_id=session_id))


def validate_training_responses(
    sample: dict[str, Any],
    *,
    sample_index: int | None = None,
) -> list[str]:
    """Validate JSONL/runtime training rows that already flattened to responses."""

    errors: list[str] = []
    session_id = str(sample.get("session_id") or "")
    where = f"sample {sample_index}" if sample_index is not None else "sample"
    if session_id:
        where = f"{where} ({session_id})"

    prompts = sample.get("prompts")
    responses = sample.get("responses")
    if prompts is None and "prompt" in sample:
        prompts = [sample.get("prompt")]
    if responses is None and "response" in sample:
        responses = [sample.get("response")]
    if not isinstance(prompts, list):
        prompts = [prompts]
    if not isinstance(responses, list):
        responses = [responses]

    event_ids: list[str] = []
    raw_events = sample.get("events_json")
    if isinstance(raw_events, str) and raw_events.strip():
        try:
            events = json.loads(raw_events)
        except json.JSONDecodeError:
            events = None
        if isinstance(events, list):
            event_ids = [
                str(event.get("id", "")).strip()
                for event in events
                if isinstance(event, dict) and str(event.get("id", "")).strip()
            ]
    for key in ("seen_events", "unseen_events"):
        values = sample.get(key) or []
        if isinstance(values, list):
            event_ids.extend(str(item).strip() for item in values if str(item).strip())

    answerable_flags = sample.get("probe_answerable")
    if not isinstance(answerable_flags, list):
        answerable_flags = [True] * len(responses)

    for index, response in enumerate(responses):
        prompt = prompts[index] if index < len(prompts) else ""
        answerable = bool(answerable_flags[index]) if index < len(answerable_flags) else True
        violation = validate_reference_text(
            response,
            answerable=answerable,
            event_ids=event_ids,
            probe_id=str(index),
            prompt=str(prompt or ""),
        )
        if violation is not None:
            errors.append(violation.message(session_id=where))
    return errors


def preflight_training_references(
    samples: Sequence[dict[str, Any]] | Any,
    *,
    max_errors: int = 50,
) -> None:
    """Fail training startup when flattened responses violate the contract.

    Do not silently drop rows: teacher caches are index/order sensitive.
    """

    errors: list[str] = []
    total = len(samples)
    for index in range(total):
        sample = samples[index]
        if not isinstance(sample, dict):
            continue
        # Skip rows with no response field (prompt-only / OPCD-style).
        if "responses" not in sample and "response" not in sample:
            continue
        row_errors = validate_training_responses(sample, sample_index=index)
        if row_errors:
            errors.extend(row_errors)
            if len(errors) >= max_errors:
                break
    if errors:
        preview = "\n".join(f"- {item}" for item in errors[:max_errors])
        more = "" if len(errors) < max_errors else "\n- ..."
        raise ValueError(
            "training data failed natural-language reference preflight "
            f"({len(errors)}+ violations shown up to {max_errors}):\n"
            f"{preview}{more}\n"
            "Repair references before training; do not silently filter samples "
            "(teacher cache alignment would break)."
        )
