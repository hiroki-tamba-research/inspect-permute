"""Fable 5 diagnose_band scout across 5 MMLU subjects (subscription-window run).

Runs ``diagnose_band`` from inspect_permute against ``anthropic/claude-fable-5``
on the same 5 subjects used by the paper's full sweep. Total cost:
5 subjects * 2 permutations * n_scout=25 = 250 API calls (~$3.75 at
$10 in / $50 out per Mtoken).

Context:
    - Fable 5 was redeployed 2026-07-01 after export-restriction lift.
    - Post-1 July safety classifier tuning changed benchmark performance
      (see BridgeBench community report).
    - Fable 5 is scheduled to leave the MAX chat model selector on 2026-07-07;
      API deprecation policy is not confirmed. This scout captures a
      post-nerf, pre-consumer-drop measurement window.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python benchmarks/fable5_scout.py

Outputs:
    benchmarks/fable5_scout_results/
        <subject>__band.json
        summary.txt
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

from inspect_ai._util.answer import answer_character
from inspect_ai.dataset import Sample, hf_dataset

from inspect_permute import diagnose_band


MODEL = "anthropic/claude-fable-5"
DATASET_PATH = "cais/mmlu"
SPLIT = "test"

SUBJECTS = [
    "elementary_mathematics",
    "college_mathematics",
    "formal_logic",
    "professional_medicine",
    "philosophy",
]

N_SCOUT = 25

OUT_DIR = Path(__file__).parent / "fable5_scout_results"


def _mmlu_record_to_sample(record: dict) -> Sample:
    return Sample(
        input=record["question"],
        choices=list(record["choices"]),
        target=answer_character(int(record["answer"])),
    )


def load_subject(subject: str) -> list[Sample]:
    dataset = hf_dataset(
        path=DATASET_PATH,
        name=subject,
        split=SPLIT,
        sample_fields=_mmlu_record_to_sample,
        limit=N_SCOUT,
        auto_id=True,
    )
    samples = list(dataset)
    assert len(samples[0].choices) == 4, f"MMLU subject {subject}: expected k=4"
    return samples


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set. Export it and re-run.", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).isoformat()

    summary_lines: list[str] = [
        f"Model: {MODEL}",
        f"Started (UTC): {started}",
        f"n_scout: {N_SCOUT}",
        f"Total API calls (planned): {2 * N_SCOUT * len(SUBJECTS)}",
        "",
        f"{'subject':<28} {'band':<8} {'base_acc':<10} {'ident':<8} {'rev':<8}",
        f"{'-'*28} {'-'*8} {'-'*10} {'-'*8} {'-'*8}",
    ]

    for subject in SUBJECTS:
        print(f"[{subject}] loading dataset...", flush=True)
        samples = load_subject(subject)
        print(f"[{subject}] running diagnose_band ({2*N_SCOUT} calls)...", flush=True)
        try:
            result = diagnose_band(
                model=MODEL,
                dataset=samples,
                n_scout=N_SCOUT,
            )
        except Exception as exc:
            print(f"[{subject}] ERROR: {exc}", file=sys.stderr, flush=True)
            summary_lines.append(f"{subject:<28} ERROR: {exc}")
            continue

        result_out = dict(result)
        result_out["subject"] = subject
        result_out["model"] = MODEL
        result_out["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()

        out_file = OUT_DIR / f"{subject}__band.json"
        out_file.write_text(json.dumps(result_out, indent=2, default=str))

        band = result.get("band", "?")
        base_acc = result.get("base_accuracy", float("nan"))
        acc_i = result.get("accuracy_identity", float("nan"))
        acc_r = result.get("accuracy_reverse", float("nan"))
        line = f"{subject:<28} {band:<8} {base_acc:<10.3f} {acc_i:<8.3f} {acc_r:<8.3f}"
        summary_lines.append(line)
        print(f"[{subject}] {line}", flush=True)

    finished = dt.datetime.now(dt.timezone.utc).isoformat()
    summary_lines.append("")
    summary_lines.append(f"Finished (UTC): {finished}")

    summary_path = OUT_DIR / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n")
    print(f"\nWrote: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
