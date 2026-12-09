"""Verify teacher top-K row counts match student response label counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from rpmem.training.data import (
    iter_prompt_response_pairs,
    tokenize_chat_prompt_response,
)
from rpmem.training.sample_store import open_sample_store
from rpmem.training.teacher_shards import TeacherLogprobStore


def student_label_count(sample: dict, tokenizer, max_seq_len: int) -> int:
    total = 0
    system_message = str(sample.get("system_message", ""))
    for prompt_text, response_text in iter_prompt_response_pairs(sample):
        _, labels = tokenize_chat_prompt_response(
            prompt_text,
            response_text,
            tokenizer,
            max_seq_len,
            system_message=system_message,
        )
        total += sum(1 for label in labels if label != -100)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--teacher_dir", required=True)
    parser.add_argument("--base_model_path", required=True)
    parser.add_argument("--max_seq_len", type=int, default=640)
    parser.add_argument("--max_mismatches", type=int, default=20)
    args = parser.parse_args()

    samples = open_sample_store([args.train_data])
    store = TeacherLogprobStore(
        args.teacher_dir, expected_max_seq_len=args.max_seq_len
    )
    store.validate_coverage(len(samples))
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model_path, trust_remote_code=True, local_files_only=True
    )

    mismatches = []
    for idx in range(len(samples)):
        sample = samples[idx]
        n_student = student_label_count(sample, tokenizer, args.max_seq_len)
        n_teacher = store[idx].num_tokens
        if n_student != n_teacher:
            mismatches.append(
                {
                    "sample_idx": idx,
                    "session_id": sample.get("session_id"),
                    "student_tokens": n_student,
                    "teacher_tokens": n_teacher,
                }
            )
            if len(mismatches) >= args.max_mismatches:
                break

    report = {
        "train_data": args.train_data,
        "teacher_dir": args.teacher_dir,
        "n_samples": len(samples),
        "checked_until": idx + 1 if len(samples) else 0,
        "mismatches": mismatches,
        "ok": not mismatches,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
