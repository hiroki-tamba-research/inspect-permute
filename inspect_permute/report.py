"""Position-bias analysis report.

Aggregates per-epoch scores produced by `position_bias_score` and runs:
  - Chi-squared test on accuracy x presented-position-of-correct-answer.
    H0: accuracy is independent of where the correct answer was placed.
  - Cramer's V for effect size.
  - Per-question consistency: which questions saw the model select a
    different presented position across permutations.

Statistical caveats
-------------------
- chi-squared assumes expected cell counts are not too small (rule of
  thumb: >=5 per cell). For exhaustive runs with few questions, each
  position may appear in the correct slot only once per question; if
  `n_questions` is small, expected counts can drop below the threshold
  and the p-value becomes unreliable. Report both `chi2` and
  `effect_size` and inspect the raw `accuracy_by_correct_position` in
  that regime.
- `inconsistent_questions` flags questions whose *selected presented
  position* varied across permutations. It is EMPTY for a perfectly
  position-biased model (always picks the same letter) and NON-EMPTY
  for a content-following model (follows the correct answer as it
  moves). Non-empty is not, by itself, a bad signal — pair with
  per-question accuracy to interpret.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import chi2_contingency


def _iter_scores(eval_logs: Iterable[Any]) -> Iterable[dict[str, Any]]:
    """Yield one dict per (sample, epoch) with the fields we need."""
    for log in eval_logs:
        samples = getattr(log, "samples", None) or []
        for sample in samples:
            scores = getattr(sample, "scores", None) or {}
            for score in scores.values():
                meta = score.metadata or {}
                if "correct_position" not in meta:
                    continue
                value = score.value
                is_correct = value == "C" or value == 1 or value is True
                yield {
                    "sample_id": sample.id,
                    "epoch": sample.epoch,
                    "correct": bool(is_correct),
                    "picked_position": meta.get("picked_position"),
                    "correct_position": meta.get("correct_position"),
                    "n_choices": meta.get("n_choices"),
                    "permutation": meta.get("permutation"),
                }


def _cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    denom = n * (min(r, c) - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0


def generate_bias_report(
    eval_logs: list[Any],
    output_path: str | Path | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Build a position-bias report from one or more `EvalLog` objects.

    Args:
        eval_logs: List of `inspect_ai.log.EvalLog` (e.g. from `eval()` return
            value or `read_eval_log(path)`).
        output_path: If set, write the report as JSON here.
        alpha: Significance threshold for `overall_bias` flag.

    Returns:
        dict with keys:
            overall_bias, p_value, effect_size,
            accuracy_by_correct_position, picked_distribution_when_wrong,
            picked_distribution_overall, inconsistent_questions,
            n_questions, n_runs, n_choices.
    """
    rows = list(_iter_scores(eval_logs))
    if not rows:
        raise ValueError("no permuted scores found in eval logs")

    k = max((r["n_choices"] or 0) for r in rows)
    if k <= 1:
        raise ValueError(f"need at least 2 choices, got n_choices={k}")

    # Contingency: rows = correct_position (0..k-1), cols = correct/incorrect.
    table = np.zeros((k, 2), dtype=int)
    picked_overall = np.zeros(k, dtype=int)
    picked_when_wrong = np.zeros(k, dtype=int)
    per_question_picks: dict[Any, set[int]] = defaultdict(set)

    for r in rows:
        cp = r["correct_position"]
        pp = r["picked_position"]
        if cp is not None and 0 <= cp < k:
            table[cp, 0 if r["correct"] else 1] += 1
        if pp is not None and 0 <= pp < k:
            picked_overall[pp] += 1
            if not r["correct"]:
                picked_when_wrong[pp] += 1
            per_question_picks[r["sample_id"]].add(pp)

    # Drop empty rows (positions never used) before chi-squared.
    nonzero_rows = table.sum(axis=1) > 0
    usable = table[nonzero_rows]
    cols_have_data = usable.shape[0] >= 2 and (usable.sum(axis=0) > 0).all()
    if cols_have_data:
        chi2, p_value, dof, _ = chi2_contingency(usable)
        v = _cramers_v(chi2, int(usable.sum()), usable.shape[0], 2)
    else:
        # Degenerate: model is perfect or perfectly-wrong; no accuracy variance
        # for the test to attribute to position.
        chi2, p_value, dof, v = 0.0, 1.0, 0, 0.0

    accuracy_by_pos = {}
    for i in range(k):
        n_i = int(table[i].sum())
        if n_i:
            accuracy_by_pos[i] = float(table[i, 0]) / n_i

    inconsistent = [sid for sid, picks in per_question_picks.items() if len(picks) > 1]

    report = {
        "overall_bias": bool(p_value < alpha),
        "p_value": float(p_value),
        "chi2": float(chi2),
        "dof": int(dof),
        "effect_size": float(v),
        "accuracy_by_correct_position": accuracy_by_pos,
        "picked_distribution_overall": {i: int(picked_overall[i]) for i in range(k)},
        "picked_distribution_when_wrong": {
            i: int(picked_when_wrong[i]) for i in range(k)
        },
        "inconsistent_questions": inconsistent,
        "n_questions": len(per_question_picks),
        "n_runs": len(rows),
        "n_choices": k,
        "alpha": alpha,
    }

    if output_path:
        Path(output_path).write_text(json.dumps(report, indent=2))

    return report
