"""Publication-grade cross-vendor x cross-subject position-bias sweep.

5 MMLU subjects (easy -> hard) x 4 vendors x 50 questions x 24 permutations
= 24,000 API calls total. Per-cell bootstrap 95% CI on Cramer's V.
Temperature=0 where supported, to remove generation nondeterminism so
remaining variance is attributable to permutation position.

Run:
    python benchmarks/full_sweep.py

Outputs:
    benchmarks/full_results/<vendor>__<subject>/
        logs/
        bias_report.json
        summary.txt
    benchmarks/full_results/matrix.json       — vendor x subject x metric
    benchmarks/full_results/matrix.txt        — human-readable table
"""

from __future__ import annotations

import json
import os
import random
import traceback
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from inspect_ai import Task, eval
from inspect_ai._eval.task.epochs import Epochs
from inspect_ai._util.answer import answer_character
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from scipy.stats import chi2_contingency

from inspect_permute import (
    generate_bias_report,
    permute_choices,
    position_bias_score,
)

DATASET_PATH = "cais/mmlu"
SPLIT = "test"
N_QUESTIONS = 50

SUBJECTS = [
    "elementary_mathematics",  # easy baseline -> shows ceiling
    "college_mathematics",     # harder math
    "formal_logic",            # abstract reasoning
    "professional_medicine",   # domain knowledge
    "philosophy",              # humanities, often subtle
]

MODELS: list[tuple[str, str]] = [
    ("OPENAI_API_KEY", "openai/gpt-4o-mini"),
    ("ANTHROPIC_API_KEY", "anthropic/claude-haiku-4-5"),
    ("GOOGLE_API_KEY", "google/gemini-2.5-flash"),
    ("XAI_API_KEY", "grok/grok-3"),
]

N_BOOT = 1000
BOOT_SEED = 20260630

OUT_DIR = Path(__file__).parent / "full_results"
MATRIX_JSON = OUT_DIR / "matrix.json"
MATRIX_TXT = OUT_DIR / "matrix.txt"


def _mmlu_record_to_sample(record: dict) -> Sample:
    return Sample(
        input=record["question"],
        choices=list(record["choices"]),
        target=answer_character(int(record["answer"])),
    )


def build_task(subject: str) -> Task:
    dataset = hf_dataset(
        path=DATASET_PATH,
        name=subject,
        split=SPLIT,
        sample_fields=_mmlu_record_to_sample,
        limit=N_QUESTIONS,
        auto_id=True,
    )
    assert len(dataset[0].choices) == 4, f"MMLU subject {subject}: expected k=4"
    return Task(
        dataset=dataset,
        solver=permute_choices(mode="exhaustive"),
        scorer=position_bias_score(),
        epochs=Epochs(24),
    )


def extract_rows(logs: list[Any]) -> list[dict]:
    """Pull (correct_position, correct) per run from eval logs for bootstrap."""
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


def bootstrap_v_ci(rows: list[dict], k: int, n_boot: int = N_BOOT) -> tuple[float, float]:
    """95% CI for Cramer's V via bootstrap over per-run records."""
    if not rows:
        return (0.0, 0.0)
    rng = random.Random(BOOT_SEED)
    n = len(rows)
    vs = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        table = np.zeros((k, 2), dtype=int)
        for r in sample:
            cp = r["correct_position"]
            if cp is not None and 0 <= cp < k:
                table[cp, 0 if r["correct"] else 1] += 1
        nonzero = table.sum(axis=1) > 0
        usable = table[nonzero]
        if usable.shape[0] < 2 or not (usable.sum(axis=0) > 0).all():
            vs.append(0.0)
            continue
        chi2, _, _, _ = chi2_contingency(usable)
        v = float(np.sqrt(chi2 / (int(usable.sum()) * (min(usable.shape) - 1))))
        vs.append(v)
    vs_arr = np.array(vs)
    return (float(np.percentile(vs_arr, 2.5)), float(np.percentile(vs_arr, 97.5)))


def run_one(model_id: str, env_var: str, subject: str) -> dict | None:
    if not os.environ.get(env_var):
        print(f"[full] SKIP {model_id} / {subject} - {env_var} not set")
        return None

    cell_id = f"{model_id.replace('/', '_')}__{subject}"
    out = OUT_DIR / cell_id
    log_dir = out / "logs"
    report_path = out / "bias_report.json"

    # Resume: if the cell already has a complete bias_report.json, load and return.
    if report_path.exists():
        try:
            cached = json.loads(report_path.read_text(encoding="utf-8"))
            if cached.get("n_runs"):
                print(f"\n[full] === {model_id} / {subject} === (cached, skipping)")
                return cached
        except Exception:
            pass  # fall through and re-run

    out.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[full] === {model_id} / {subject} ===")

    try:
        logs = eval(
            build_task(subject),
            model=model_id,
            log_dir=str(log_dir),
            display="rich",
            max_connections=10,
            retry_on_error=2,
            temperature=0,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[full] ERROR {model_id}/{subject}: {exc}")
        traceback.print_exc()
        return None

    report = generate_bias_report(logs)
    rows = extract_rows(logs)
    v_lo, v_hi = bootstrap_v_ci(rows, k=int(report["n_choices"]))

    cell = dict(report)
    cell["effect_size_ci"] = [v_lo, v_hi]
    cell["dataset_info"] = {
        "path": DATASET_PATH, "name": subject, "split": SPLIT,
        "n_questions_requested": N_QUESTIONS, "model": model_id,
        "temperature": 0, "n_boot": N_BOOT,
    }
    report_path.write_text(json.dumps(cell, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text(_format_cell(model_id, subject, cell), encoding="utf-8")
    return cell


def _format_cell(model_id: str, subject: str, cell: dict) -> str:
    lo, hi = cell["effect_size_ci"]
    lines = [
        f"model: {model_id}",
        f"subject: {subject}",
        f"n_runs: {cell['n_runs']}  n_questions: {cell['n_questions']}",
        f"chi2={cell['chi2']:.4f} dof={cell['dof']} p={cell['p_value']:.4g}",
        f"V={cell['effect_size']:.4f}  95% CI=[{lo:.4f}, {hi:.4f}]",
        f"overall_bias (alpha={cell['alpha']}): {cell['overall_bias']}",
        "accuracy by correct position:",
    ]
    for pos, acc in sorted(cell["accuracy_by_correct_position"].items()):
        lines.append(f"  {answer_character(int(pos))}: {acc:.3f}")
    return "\n".join(lines)


def _matrix_table(matrix: dict[str, dict[str, dict]]) -> str:
    vendors = [m for _, m in MODELS]
    header = ["subject"] + [v.split("/", 1)[1] for v in vendors]
    rows = [header]
    for subject in SUBJECTS:
        row = [subject]
        for v in vendors:
            cell = matrix.get(v, {}).get(subject)
            if cell is None:
                row.append("--")
            else:
                lo, hi = cell["effect_size_ci"]
                flag = "*" if cell["overall_bias"] else " "
                row.append(f"V={cell['effect_size']:.2f} [{lo:.2f},{hi:.2f}]{flag}")
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    out = []
    for ri, row in enumerate(rows):
        out.append("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)))
        if ri == 0:
            out.append("  ".join("-" * w for w in widths))
    out.append("")
    out.append("legend: V = Cramer's V; [lo,hi] = bootstrap 95% CI; * = p<0.05")
    return "\n".join(out)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matrix: dict[str, dict[str, dict]] = defaultdict(dict)
    n_total = len(MODELS) * len(SUBJECTS)
    n_done = 0
    for env_var, model_id in MODELS:
        for subject in SUBJECTS:
            n_done += 1
            print(f"\n[full] cell {n_done}/{n_total}")
            cell = run_one(model_id, env_var, subject)
            if cell is not None:
                matrix[model_id][subject] = cell
                # Save partial matrix after each cell so a crash doesn't lose work.
                MATRIX_JSON.write_text(json.dumps(matrix, indent=2), encoding="utf-8")

    table = _matrix_table(matrix)
    n_cells = sum(len(v) for v in matrix.values())
    summary = "\n".join([
        f"Publication sweep: {N_QUESTIONS} Q x 24 perms x {len(SUBJECTS)} subj x {len(MODELS)} vendors",
        f"({n_cells}/{n_total} cells completed, temperature=0, bootstrap n={N_BOOT})",
        "",
        table,
    ])
    MATRIX_TXT.write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"\n[full] matrix json: {MATRIX_JSON}")
    print(f"[full] matrix txt:  {MATRIX_TXT}")


if __name__ == "__main__":
    main()
