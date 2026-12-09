"""Repair polluted JSONL responses into natural-language references via API.

Keeps existing prompts / probe order. Regenerates only invalid references from
question + cited event text. Does NOT paste full event bodies as answers.

Designed for HypernetDataset rows (prompts/responses[/probe_evidence_event_ids]).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rpmem.training.corpus.reference_contract import (
    REFERENCE_RETRY_FEEDBACK,
    UNANSWERABLE_REFERENCE,
    looks_like_event_id_only_answer,
    validate_reference_text,
)

REPAIR_SYSTEM = """You repair memory-probe answers.
Return ONLY a JSON object. No markdown.

Each reference must be a concise natural-language answer to the matching prompt,
grounded only in the provided event text. Prefer a short phrase that answers the
question (e.g. "The user prefers unsweetened latte.") over dumping the whole event.

Rules:
- Never put event IDs, evidence lists, or placeholders like "..." in reference.
- Put event IDs only in evidence_event_ids.
- Answer in the same language as the question.
- If the cited events do not contain the answer, set answerable=false,
  reference to a short statement that the context lacks the information,
  and evidence_event_ids to [].
"""

EVENT_ID_RE = re.compile(r"^e\d+$", re.IGNORECASE)


def _parse_events(events_json: Any) -> dict[str, str]:
    if isinstance(events_json, str):
        if not events_json.strip():
            return {}
        events = json.loads(events_json)
    else:
        events = events_json or []
    out: dict[str, str] = {}
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        eid = str(event.get("id") or event.get("event_id") or f"e{index}").strip()
        content = str(event.get("content") or "").strip()
        if eid:
            out[eid] = content
    return out


def _infer_evidence(
    response: str,
    explicit: list[str] | None,
    event_ids: set[str],
) -> list[str]:
    if explicit:
        cleaned = [str(x).strip() for x in explicit if str(x).strip() in event_ids]
        if cleaned:
            return cleaned
    text = str(response or "").strip()
    if EVENT_ID_RE.match(text) and text in event_ids:
        return [text]
    if text.startswith("[") and text.endswith("]"):
        try:
            payload = json.loads(text.replace("'", '"'))
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, list):
            ids = [str(x).strip() for x in payload if str(x).strip() in event_ids]
            if ids:
                return ids
    parts = [p for p in re.split(r"[\s,;|/]+", text) if p]
    if len(parts) >= 2 and all(EVENT_ID_RE.match(p) and p in event_ids for p in parts):
        return parts
    # fallback: no reliable evidence
    return []


def _needs_repair(
    response: str,
    *,
    answerable: bool,
    event_ids: set[str],
) -> bool:
    return (
        validate_reference_text(
            response, answerable=answerable, event_ids=event_ids
        )
        is not None
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in model output: {text[:240]!r}")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("decoded JSON is not an object")
    return payload


class DeepSeekClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        retries: int = 6,
    ):
        if not api_key:
            raise ValueError("API key is empty")
        self.api_key = api_key
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.retries = retries

    def chat_json(self, user_prompt: str, *, attempt: int = 0) -> dict[str, Any]:
        system = REPAIR_SYSTEM
        if attempt:
            system = system + "\n" + REFERENCE_RETRY_FEEDBACK
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_exc: Exception | None = None
        for retry in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                content = str(payload["choices"][0]["message"]["content"])
                return _extract_json_object(content)
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                KeyError,
                json.JSONDecodeError,
                ValueError,
            ) as exc:
                last_exc = exc
                # Honor Retry-After on HTTP 429 when present.
                sleep_s = min(2**retry, 60)
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    if retry_after and str(retry_after).isdigit():
                        sleep_s = max(sleep_s, int(retry_after))
                time.sleep(sleep_s)
        assert last_exc is not None
        raise last_exc


def _build_repair_prompt(
    *,
    events: dict[str, str],
    items: list[dict[str, Any]],
) -> str:
    event_blocks = []
    needed = sorted({eid for item in items for eid in item["evidence_event_ids"]})
    if not needed:
        needed = sorted(events)
    for eid in needed:
        content = events.get(eid, "")
        event_blocks.append(f"[event_id={eid}]\n{content[:3000]}")
    lines = [
        "Repair the references for these probes.",
        "Return JSON: {\"answers\":[{\"index\":0,\"reference\":\"...\","
        "\"answerable\":true,\"evidence_event_ids\":[\"e0\"]}]}",
        "",
        "Events:",
        "\n\n".join(event_blocks) if event_blocks else "(no events)",
        "",
        "Probes:",
    ]
    for item in items:
        lines.append(
            json.dumps(
                {
                    "index": item["index"],
                    "prompt": item["prompt"],
                    "suggested_evidence_event_ids": item["evidence_event_ids"],
                    "previous_invalid_reference": item["previous"],
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(lines)


def _normalize_answers(
    payload: dict[str, Any],
    items: list[dict[str, Any]],
    events: dict[str, str],
) -> dict[int, dict[str, Any]]:
    raw = payload.get("answers", payload.get("p", []))
    if not isinstance(raw, list):
        raise ValueError("answers must be a list")
    by_index: dict[int, dict[str, Any]] = {}
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        if "index" in entry:
            index = int(entry["index"])
            reference = entry.get("reference", entry.get("answer", ""))
            answerable = entry.get("answerable", True)
            evidence = entry.get("evidence_event_ids") or []
        elif isinstance(entry.get("p"), list):
            continue
        else:
            # tolerate compact accidental shapes
            continue
        if isinstance(answerable, str):
            answerable = answerable.strip().casefold() not in {"0", "false", "no"}
        else:
            answerable = bool(answerable)
        evidence = [str(x).strip() for x in evidence if str(x).strip() in events]
        reference = str(reference or "").strip()
        by_index[index] = {
            "reference": reference,
            "answerable": answerable,
            "evidence_event_ids": evidence if answerable else [],
        }
    # fill missing / invalid with retry-ready gaps
    return by_index


def repair_row(
    row: dict[str, Any],
    client: DeepSeekClient,
    *,
    max_attempts: int = 3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    events = _parse_events(row.get("events_json"))
    event_ids = set(events)
    prompts = list(row.get("prompts") or [])
    responses = list(row.get("responses") or [])
    if len(responses) < len(prompts):
        responses.extend([""] * (len(prompts) - len(responses)))
    answerable_flags = list(row.get("probe_answerable") or [True] * len(prompts))
    if len(answerable_flags) < len(prompts):
        answerable_flags.extend([True] * (len(prompts) - len(answerable_flags)))
    evidence_lists = list(row.get("probe_evidence_event_ids") or [])
    if len(evidence_lists) < len(prompts):
        evidence_lists.extend([[] for _ in range(len(prompts) - len(evidence_lists))])

    to_fix: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts):
        response = responses[index] if index < len(responses) else ""
        answerable = bool(answerable_flags[index])
        explicit = evidence_lists[index] if index < len(evidence_lists) else []
        if isinstance(explicit, str):
            explicit = [explicit]
        evidence = _infer_evidence(str(response), list(explicit or []), event_ids)
        if not _needs_repair(str(response), answerable=answerable, event_ids=event_ids):
            # still refresh evidence field if empty but response ok
            if evidence and not evidence_lists[index]:
                evidence_lists[index] = evidence
            continue
        to_fix.append(
            {
                "index": index,
                "prompt": str(prompt),
                "previous": str(response),
                "evidence_event_ids": evidence,
                "answerable": answerable,
            }
        )

    stats = {
        "probes": len(prompts),
        "repaired": 0,
        "unchanged": len(prompts) - len(to_fix),
        "failed": 0,
    }
    if not to_fix:
        return row, stats

    remaining = {item["index"]: item for item in to_fix}
    for attempt in range(max_attempts):
        if not remaining:
            break
        batch = list(remaining.values())
        payload = client.chat_json(
            _build_repair_prompt(events=events, items=batch),
            attempt=attempt,
        )
        answers = _normalize_answers(payload, batch, events)
        for index, item in list(remaining.items()):
            ans = answers.get(index)
            if ans is None:
                continue
            reference = ans["reference"]
            answerable = bool(ans["answerable"])
            evidence = ans["evidence_event_ids"]
            # If model omitted evidence but we had a clear eid suggestion, keep it
            # only when answerable and reference is valid NL.
            if answerable and not evidence and item["evidence_event_ids"]:
                evidence = list(item["evidence_event_ids"])
            if not answerable:
                if not reference:
                    reference = UNANSWERABLE_REFERENCE
                evidence = []
            violation = validate_reference_text(
                reference, answerable=answerable, event_ids=event_ids
            )
            if violation is not None:
                continue
            if answerable and not evidence:
                continue
            if looks_like_event_id_only_answer(reference, event_ids=event_ids):
                continue
            responses[index] = reference
            answerable_flags[index] = answerable
            evidence_lists[index] = evidence
            remaining.pop(index, None)
            stats["repaired"] += 1

    stats["failed"] = len(remaining)
    # Leave failed probes unchanged (still invalid) so hard preflight rejects them;
    # do not invent unanswerable labels or paste event bodies.
    if remaining:
        stats["failed_indices"] = sorted(remaining)

    out = dict(row)
    out["responses"] = responses
    out["probe_answerable"] = answerable_flags
    out["probe_evidence_event_ids"] = evidence_lists
    out["reference_repair"] = {
        "policy": "nl_reference_repair_v1",
        "repaired": stats["repaired"],
        "failed": stats["failed"],
        "unchanged": stats["unchanged"],
    }
    return out, stats


def _load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = str(row.get("session_id") or "")
            if sid:
                done.add(sid)
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failures-out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base_url", default="https://api.deepseek.com")
    parser.add_argument("--api_key_env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--max_attempts", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "")
    client = DeepSeekClient(
        api_key=api_key, model=args.model, base_url=args.base_url
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures_out = args.failures_out or args.output.with_suffix(".failures.jsonl")
    done = _load_done_ids(args.output) if args.resume else set()

    rows: list[tuple[int, dict[str, Any]]] = []
    with args.input.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index < args.offset:
                continue
            if args.limit and len(rows) >= args.limit:
                break
            row = json.loads(line)
            sid = str(row.get("session_id") or index)
            if sid in done:
                continue
            rows.append((index, row))

    totals = {"rows": 0, "repaired": 0, "failed_probes": 0, "unchanged": 0}
    mode = "a" if args.resume and args.output.exists() else "w"
    out_f = args.output.open(mode, encoding="utf-8")
    fail_f = failures_out.open("a" if mode == "a" else "w", encoding="utf-8")

    def work(item: tuple[int, dict[str, Any]]):
        index, row = item
        try:
            repaired, stats = repair_row(row, client, max_attempts=args.max_attempts)
            return index, repaired, stats, None
        except Exception as exc:  # noqa: BLE001 - isolate per-row failures
            return index, row, None, str(exc)

    # Preserve input row order in the output file. Teacher caches key by sample
    # index, so completion-order writes would break train/teacher alignment.
    pending_results: dict[int, tuple[dict[str, Any], dict[str, Any] | None, str | None]] = {}
    next_write_pos = 0
    ordered_indices = [index for index, _ in rows]
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(work, item) for item in rows]
            for fut in as_completed(futures):
                index, repaired, stats, err = fut.result()
                pending_results[index] = (repaired, stats, err)
                while (
                    next_write_pos < len(ordered_indices)
                    and ordered_indices[next_write_pos] in pending_results
                ):
                    write_index = ordered_indices[next_write_pos]
                    row_out, row_stats, row_err = pending_results.pop(write_index)
                    totals["rows"] += 1
                    if row_err is not None:
                        fail_f.write(
                            json.dumps(
                                {
                                    "session_id": row_out.get("session_id"),
                                    "row_index": write_index,
                                    "error": row_err,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        fail_f.flush()
                    else:
                        assert row_stats is not None
                        totals["repaired"] += row_stats["repaired"]
                        totals["failed_probes"] += row_stats["failed"]
                        totals["unchanged"] += row_stats["unchanged"]
                        out_f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                        out_f.flush()
                        if row_stats["failed"]:
                            fail_f.write(
                                json.dumps(
                                    {
                                        "session_id": row_out.get("session_id"),
                                        "row_index": write_index,
                                        "failed_probes": row_stats["failed"],
                                        "reference_repair": row_out.get(
                                            "reference_repair"
                                        ),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            fail_f.flush()
                    next_write_pos += 1
                    if totals["rows"] % 50 == 0:
                        print(
                            json.dumps({"progress": totals}, ensure_ascii=False),
                            flush=True,
                        )
    finally:
        out_f.close()
        fail_f.close()

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "failures_out": str(failures_out),
        "model": args.model,
        "totals": totals,
    }
    summary_path = args.output.with_suffix(".repair_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if totals["failed_probes"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
