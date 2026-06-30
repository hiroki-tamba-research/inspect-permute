"""4-vendor cross-vendor position bias sweep on MMLU elementary_mathematics.

Same dataset / permutation protocol as `pilot.py`, run across 4 vendors,
producing per-vendor reports plus a single combined cross-vendor summary.

Run:
    python benchmarks/sweep.py

Requires:
    OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, XAI_API_KEY in env.
    (Any missing vendor is skipped with a warning; partial results are saved.)

Outputs:
    benchmarks/sweep_results/<vendor>_<model>/
        logs/
        bias_report.json
        summary.txt
    benchmarks/sweep_results/cross_vendor_report.json
    benchmarks/sweep_results/cross_vendor_summary.txt
"""

from __future__ import annotations

import json
import os
import traceback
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

MODELS: list[tuple[str, str]] = [
    # (env_var_required, model_id)
    ("OPENAI_API_KEY", "openai/gpt-4o-mini"),
    ("ANTHROPIC_API_KEY", "anthropic/claude-haiku-4-5"),
    ("GOOGLE_API_KEY", "google/gemini-2.5-flash"),
    ("XAI_API_KEY", "grok/grok-3"),
]

OUT_DIR = Path(__file__).parent / "sweep_results"
COMBINED_REPORT = OUT_DIR / "cross_vendor_report.json"
COMBINED_SUMMARY = OUT_DIR / "cross_vendor_summary.txt"


def _mmlu_record_to_sample(record: dict) -> Sample:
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
    assert len(dataset[0].choices) == 4, "sweep assumes k=4 (MMLU)"
    return Task(
        dataset=dataset,
        solver=permute_choices(mode="exhaustive"),
        scorer=position_bias_score(),
        epochs=Epochs(24),
    )


def run_one(model_id: str, env_var: str) -> dict | None:
    if not os.environ.get(env_var):
        print(f"[sweep] SKIP {model_id} - {env_var} not set")
        return None

    safe_name = model_id.replace("/", "_")
    out = OUT_DIR / safe_name
    log_dir = out / "logs"
    out.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[sweep] === {model_id} ===")
    print(f"[sweep] {N_QUESTIONS * 24} calls expected")

    try:
        logs = eval(
            build_task(),
            model=model_id,
            log_dir=str(log_dir),
            display="rich",
            max_connections=10,
            retry_on_error=2,
        )
    except Exception as exc:  # noqa: BLE001 - keep sweep alive
        print(f"[sweep] ERROR running {model_id}: {exc}")
        traceback.print_exc()
        return None

    report = generate_bias_report(logs)
    report_with_info = dict(report)
    report_with_info["dataset_info"] = {
        "path": DATASET_PATH,
        "name": DATASET_NAME,
        "split": SPLIT,
        "n_questions_requested": N_QUESTIONS,
        "model": model_id,
    }
    (out / "bias_report.json").write_text(
        json.dumps(report_with_info, indent=2), encoding="utf-8"
    )
    (out / "summary.txt").write_text(_format_one(model_id, report), encoding="utf-8")
    return report_with_info


def _format_one(model_id: str, report: dict) -> str:
    lines = [
        f"model: {model_id}",
        f"n_runs: {report['n_runs']}  n_questions: {report['n_questions']}",
        f"chi2={report['chi2']:.4f} dof={report['dof']} p={report['p_value']:.4g} V={report['effect_size']:.4f}",
        f"overall_bias (alpha={report['alpha']}): {report['overall_bias']}",
        "accuracy by correct position:",
    ]
    for pos, acc in sorted(report["accuracy_by_correct_position"].items()):
        lines.append(f"  {answer_character(int(pos))}: {acc:.3f}")
    lines.append("picked-position (incorrect only):")
    for pos, n in sorted(report["picked_distribution_when_wrong"].items()):
        lines.append(f"  {answer_character(int(pos))}: {n}")
    return "\n".join(lines)


def _cross_vendor_table(results: dict[str, dict]) -> str:
    if not results:
        return "no successful vendor runs"

    header = ["model", "n_runs", "acc_A", "acc_B", "acc_C", "acc_D", "p", "V", "bias"]
    rows = [header]
    for model_id, r in results.items():
        acc = r["accuracy_by_correct_position"]
        rows.append(
            [
                model_id,
                str(r["n_runs"]),
                f"{acc.get('0', acc.get(0, 0)):.3f}",
                f"{acc.get('1', acc.get(1, 0)):.3f}",
                f"{acc.get('2', acc.get(2, 0)):.3f}",
                f"{acc.get('3', acc.get(3, 0)):.3f}",
                f"{r['p_value']:.2e}",
                f"{r['effect_size']:.3f}",
                "YES" if r["overall_bias"] else "no",
            ]
        )

    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    out_lines = []
    for ri, row in enumerate(rows):
        out_lines.append(
            "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        )
        if ri == 0:
            out_lines.append("  ".join("-" * w for w in widths))
    return "\n".join(out_lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for env_var, model_id in MODELS:
        r = run_one(model_id, env_var)
        if r is not None:
            results[model_id] = r

    if not results:
        print("\n[sweep] no vendors completed")
        return

    COMBINED_REPORT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    table = _cross_vendor_table(results)
    summary = "\n".join(
        [
            f"Cross-vendor position bias sweep - {DATASET_NAME} x {N_QUESTIONS} questions x 24 perms",
            f"({len(results)}/{len(MODELS)} vendors completed)",
            "",
            table,
        ]
    )
    COMBINED_SUMMARY.write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"\n[sweep] cross-vendor report:  {COMBINED_REPORT}")
    print(f"[sweep] cross-vendor summary: {COMBINED_SUMMARY}")


if __name__ == "__main__":
    main()
