"""Fable 5 x professional_medicine full sweep (single-cell post-hoc).

Runs the paper's exhaustive permutation sweep for a single (model, subject)
cell: anthropic/claude-fable-5 x professional_medicine. This is the only
MMLU subject in the middle band for Fable 5 (base accuracy 0.840, see
fable5_scout_results/professional_medicine__band.json), so it is the only
cell where a Cramer's V position-bias estimate is meaningful.

Total cost: 24 permutations * 50 questions = 1,200 API calls
(~$4.20 at Fable 5 pricing $10 in / $50 out per Mtok).

Motivation: Fable 5 leaves the MAX chat model selector on 2026-07-07;
API deprecation policy is not confirmed. This sweep is executed early
to lock the measurement before the availability window potentially closes.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python benchmarks/fable5_pmedicine_sweep.py

Outputs:
    benchmarks/fable5_pmedicine_results/
        logs/
        bias_report.json
        summary.txt
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from inspect_ai import Task, eval
from inspect_ai._eval.task.epochs import Epochs
from inspect_ai._util.answer import answer_character
from inspect_ai.dataset import Sample, hf_dataset
from scipy.stats import chi2_contingency

from inspect_permute import (
    generate_bias_report,
    permute_choices,
    position_bias_score,
)

MODEL = "anthropic/claude-fable-5"
SUBJECT = "professional_medicine"
DATASET_PATH = "cais/mmlu"
SPLIT = "test"
N_QUESTIONS = 50

N_BOOT = 1000
BOOT_SEED = 20260704

OUT_DIR = Path(__file__).parent / "fable5_pmedicine_results"


def _mmlu_record_to_sample(record: dict) -> Sample:
    return Sample(
        input=record["question"],
        choices=list(record["choices"]),
        target=answer_character(int(record["answer"])),
    )


def build_task() -> Task:
    dataset = hf_dataset(
        path=DATASET_PATH,
        name=SUBJECT,
        split=SPLIT,
        sample_fields=_mmlu_record_to_sample,
        limit=N_QUESTIONS,
        auto_id=True,
    )
    assert len(dataset[0].choices) == 4, f"MMLU subject {SUBJECT}: expected k=4"
    return Task(
        dataset=dataset,
        solver=permute_choices(mode="exhaustive"),
        scorer=position_bias_score(),
        epochs=Epochs(24),
    )


def extract_rows(logs: list[Any]) -> list[dict]:
    rows = []
    for log in logs:
        for sample in (log.samples or []):
            for score in (sample.scores or {}).values():
                meta = score.metadata or {}
                if "correct_position" not in meta:
                    continue
                value = score.value
                rows.append({
                    "correct_position": meta["correct_position"],
                    "correct": value in ("C", 1, True),
                })
    return rows


def cramers_v(rows: list[dict], k: int) -> float:
    if not rows:
        return 0.0
    table = [[0] * 2 for _ in range(k)]
    for r in rows:
        pos = r["correct_position"]
        col = 1 if r["correct"] else 0
        if 0 <= pos < k:
            table[pos][col] += 1
    arr = np.array(table)
    if arr.sum() == 0 or (arr.sum(axis=0) == 0).any() or (arr.sum(axis=1) == 0).any():
        return 0.0
    chi2, _, _, _ = chi2_contingency(arr, correction=False)
    n = arr.sum()
    return float(np.sqrt(chi2 / (n * (min(arr.shape) - 1))))


def bootstrap_v_ci(rows: list[dict], k: int, n_boot: int = N_BOOT) -> tuple[float, float]:
    if not rows:
        return (0.0, 0.0)
    rng = random.Random(BOOT_SEED)
    n = len(rows)
    vs = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        vs.append(cramers_v(sample, k))
    vs.sort()
    lo = vs[int(0.025 * n_boot)]
    hi = vs[int(0.975 * n_boot)]
    return (lo, hi)


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(exist_ok=True)
    logs_dir = OUT_DIR / "logs"
    logs_dir.mkdir(exist_ok=True)

    started = dt.datetime.now(dt.timezone.utc).isoformat()
    print(f"[start] {started}", flush=True)
    print(f"[config] model={MODEL} subject={SUBJECT} n_q={N_QUESTIONS} epochs=24", flush=True)
    print(f"[config] total calls={N_QUESTIONS * 24}", flush=True)

    task = build_task()

    try:
        logs = eval(
            task,
            model=MODEL,
            log_dir=str(logs_dir),
            display="plain",
            max_connections=10,
            retry_on_error=2,
            temperature=0,
        )
    except Exception as exc:
        traceback.print_exc()
        print(f"[FAIL] eval raised: {exc}", file=sys.stderr, flush=True)
        return 1

    print(f"[eval] complete, {len(logs)} log(s)", flush=True)

    rows = extract_rows(logs)
    print(f"[extract] {len(rows)} rows for bootstrap", flush=True)

    k = 4
    v = cramers_v(rows, k)
    ci_lo, ci_hi = bootstrap_v_ci(rows, k)

    report = generate_bias_report(logs) if logs else {}

    finished = dt.datetime.now(dt.timezone.utc).isoformat()

    result = {
        "model": MODEL,
        "subject": SUBJECT,
        "n_questions": N_QUESTIONS,
        "epochs": 24,
        "n_calls": N_QUESTIONS * 24,
        "n_rows_extracted": len(rows),
        "cramers_v": v,
        "cramers_v_ci_95": [ci_lo, ci_hi],
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "started_utc": started,
        "finished_utc": finished,
        "bias_report": report,
    }

    out_json = OUT_DIR / "bias_report.json"
    out_json.write_text(json.dumps(result, indent=2, default=str))

    summary = [
        f"Model: {MODEL}",
        f"Subject: {SUBJECT}",
        f"Started (UTC): {started}",
        f"Finished (UTC): {finished}",
        f"Total calls: {N_QUESTIONS * 24}",
        f"Extracted rows: {len(rows)}",
        "",
        f"Cramer's V: {v:.4f}",
        f"95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]  (bootstrap n={N_BOOT}, seed={BOOT_SEED})",
    ]
    (OUT_DIR / "summary.txt").write_text("\n".join(summary) + "\n")

    for line in summary:
        print(line, flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
