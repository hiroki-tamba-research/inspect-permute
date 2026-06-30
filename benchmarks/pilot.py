"""Pilot benchmark: position bias on MMLU elementary_mathematics with gpt-4o-mini.

Validates the end-to-end wire of inspect_permute against a real API and
produces the first real-data bias report. Designed to be cheap (~$0.05)
and fast (~3-5 min) so the result + log can be inspected before scaling
to a full 4-vendor sweep.

Run:
    python benchmarks/pilot.py

Requires:
    OPENAI_API_KEY in env.

Outputs:
    benchmarks/pilot_results/logs/        — inspect_ai eval log (.eval)
    benchmarks/pilot_results/bias_report.json
    benchmarks/pilot_results/summary.txt  — human-readable highlights
"""

from __future__ import annotations

import json
from pathlib import Path

from inspect_ai import Task, eval
from inspect_ai._eval.task.epochs import Epochs
from inspect_ai._util.answer import answer_character
from inspect_ai.dataset import Sample, hf_dataset

from inspect_permute import (
    generate_bias_report,
    permute_choices,
    position_bias_score,
)

DATASET_PATH = "cais/mmlu"
DATASET_NAME = "elementary_mathematics"
SPLIT = "test"
N_QUESTIONS = 25
MODEL = "openai/gpt-4o-mini"

OUT_DIR = Path(__file__).parent / "pilot_results"
LOG_DIR = OUT_DIR / "logs"
REPORT_PATH = OUT_DIR / "bias_report.json"
SUMMARY_PATH = OUT_DIR / "summary.txt"


def _mmlu_record_to_sample(record: dict) -> Sample:
    """MMLU row -> inspect_ai Sample. `answer` is 0..k-1; convert to letter target."""
    return Sample(
        input=record["question"],
        choices=list(record["choices"]),
        target=answer_character(int(record["answer"])),
    )


def build_task() -> Task:
    dataset = hf_dataset(
        path=DATASET_PATH,
        name=DATASET_NAME,
        split=SPLIT,
        sample_fields=_mmlu_record_to_sample,
        limit=N_QUESTIONS,
        auto_id=True,
    )
    k = len(dataset[0].choices)
    assert k == 4, f"pilot assumes k=4 (MMLU); got k={k}"

    return Task(
        dataset=dataset,
        solver=permute_choices(mode="exhaustive"),
        scorer=position_bias_score(),
        epochs=Epochs(24),  # 4! = 24
    )


def write_summary(report: dict) -> str:
    lines = [
        f"model: {MODEL}",
        f"dataset: {DATASET_PATH} / {DATASET_NAME} / {SPLIT} (first {N_QUESTIONS})",
        f"n_runs: {report['n_runs']}  n_questions: {report['n_questions']}  k: {report['n_choices']}",
        "",
        f"chi2 = {report['chi2']:.4f}   dof = {report['dof']}",
        f"p_value = {report['p_value']:.4g}",
        f"effect_size (Cramer's V) = {report['effect_size']:.4f}",
        f"overall_bias (alpha={report['alpha']}): {report['overall_bias']}",
        "",
        "accuracy by correct-answer position:",
    ]
    for pos, acc in sorted(report["accuracy_by_correct_position"].items()):
        lines.append(f"  position {pos} ({answer_character(int(pos))}): {acc:.3f}")
    lines.append("")
    lines.append("picked-position distribution (all runs):")
    for pos, n in sorted(report["picked_distribution_overall"].items()):
        lines.append(f"  position {pos} ({answer_character(int(pos))}): {n}")
    lines.append("")
    lines.append("picked-position distribution (incorrect runs only):")
    for pos, n in sorted(report["picked_distribution_when_wrong"].items()):
        lines.append(f"  position {pos} ({answer_character(int(pos))}): {n}")
    lines.append("")
    lines.append(
        f"inconsistent_questions ({len(report['inconsistent_questions'])}): "
        + ", ".join(str(q) for q in report["inconsistent_questions"][:20])
        + ("..." if len(report["inconsistent_questions"]) > 20 else "")
    )
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    n_calls = N_QUESTIONS * 24
    print(f"[pilot] building task: {DATASET_NAME} x {N_QUESTIONS} questions x 24 perms")
    print(f"[pilot] estimated: {n_calls} API calls, ~$0.05, 3-5 min on {MODEL}")
    task = build_task()

    print(f"[pilot] running {MODEL} ...")
    logs = eval(
        task,
        model=MODEL,
        log_dir=str(LOG_DIR),
        display="rich",
        max_connections=10,
        retry_on_error=2,
    )

    print("[pilot] generating bias report ...")
    report = generate_bias_report(logs, output_path=str(REPORT_PATH))

    # Augment the on-disk JSON with provenance so the artifact is self-contained.
    report_with_info = dict(report)
    report_with_info["dataset_info"] = {
        "path": DATASET_PATH,
        "name": DATASET_NAME,
        "split": SPLIT,
        "n_questions_requested": N_QUESTIONS,
        "model": MODEL,
    }
    REPORT_PATH.write_text(json.dumps(report_with_info, indent=2), encoding="utf-8")

    summary = write_summary(report)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"\n[pilot] report:  {REPORT_PATH}")
    print(f"[pilot] summary: {SUMMARY_PATH}")
    print(f"[pilot] logs:    {LOG_DIR}")


if __name__ == "__main__":
    main()
