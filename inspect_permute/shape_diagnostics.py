"""Position-bias shape diagnostics and mechanism classification.

Extends `generate_bias_report` with:
- Spearman ρ between presented position and accuracy-at-position
- Bootstrap 95% CI for ρ
- Mechanism classifier with **p-value gating** (refinement of the v0.1
  preregistered classifier, which had a boundary flaw exposed during
  the 2026-06-30 full sweep — see paper Section 5).

Classification rule (refined):

    if p_value >= alpha OR V < V_floor: inactive
    elif rho <= rho_processing: processing_load
    else: content_ambiguity

This guards against the boundary case where V crosses the floor by chance
without statistical significance (e.g. Grok × elementary V=0.058, p=0.26
during the 2026-06-30 sweep — the v0.1 classifier formally labeled it
content_ambiguity despite the lack of bias signal).
"""

from __future__ import annotations

import random
from typing import Any, Iterable, Literal

import numpy as np
from scipy.stats import chi2_contingency, spearmanr


MechanismClass = Literal["inactive", "processing_load", "content_ambiguity"]


def _iter_score_rows(eval_logs: Iterable[Any]) -> list[dict]:
    rows = []
    for log in eval_logs:
        for sample in getattr(log, "samples", None) or []:
            for score in (getattr(sample, "scores", None) or {}).values():
                meta = score.metadata or {}
                if "correct_position" not in meta:
                    continue
                value = score.value
                rows.append(
                    {
                        "sample_id": sample.id,
                        "epoch": sample.epoch,
                        "correct_position": meta.get("correct_position"),
                        "picked_position": meta.get("picked_position"),
                        "n_choices": meta.get("n_choices"),
                        "correct": value in ("C", 1, True),
                    }
                )
    return rows


def _build_contingency(rows: list[dict], k: int) -> np.ndarray:
    table = np.zeros((k, 2), dtype=int)
    for r in rows:
        cp = r["correct_position"]
        if cp is not None and 0 <= cp < k:
            table[cp, 0 if r["correct"] else 1] += 1
    return table


def _accuracy_by_position(table: np.ndarray) -> list[float]:
    accs = []
    for i in range(table.shape[0]):
        n = int(table[i].sum())
        accs.append(float(table[i, 0]) / n if n else float("nan"))
    return accs


def _spearman_rho(accs: list[float]) -> float:
    valid = [(i, a) for i, a in enumerate(accs) if not np.isnan(a)]
    if len(valid) < 2:
        return 0.0
    ranks, vals = zip(*valid)
    rho, _ = spearmanr(ranks, vals)
    return float(rho) if not np.isnan(rho) else 0.0


def _chi2_v_p(table: np.ndarray) -> tuple[float, float, int, float]:
    """Return (chi2, p_value, dof, V). Falls back to (0, 1, 0, 0) on degeneracy."""
    nonzero_rows = table.sum(axis=1) > 0
    usable = table[nonzero_rows]
    if usable.shape[0] < 2 or not (usable.sum(axis=0) > 0).all():
        return 0.0, 1.0, 0, 0.0
    chi2, p, dof, _ = chi2_contingency(usable)
    n = int(usable.sum())
    denom = n * (min(usable.shape) - 1)
    v = float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0
    return float(chi2), float(p), int(dof), v


def classify(
    V: float,
    p_value: float,
    rho: float,
    V_floor: float = 0.05,
    rho_processing: float = -0.5,
    alpha: float = 0.05,
) -> MechanismClass:
    """Refined classifier with p-value gating.

    A cell is `inactive` if either the effect size is too small to be
    meaningful OR the chi-squared test is not significant. This corrects
    the v0.1 preregistered classifier which gated only on V — at the
    boundary (V≈0.05–0.07, p≫0.05) it could mis-label a noise cell as
    content_ambiguity.
    """
    if p_value >= alpha or V < V_floor:
        return "inactive"
    if rho <= rho_processing:
        return "processing_load"
    return "content_ambiguity"


def bootstrap_rho_ci(
    rows: list[dict],
    k: int,
    n_boot: int = 1000,
    seed: int = 20260630,
) -> tuple[float, float]:
    """95% CI for Spearman ρ via bootstrap over per-run records."""
    if not rows:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(rows)
    rhos = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        table = _build_contingency(sample, k)
        accs = _accuracy_by_position(table)
        rhos.append(_spearman_rho(accs))
    arr = np.array(rhos)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def diagnose_cell(
    eval_logs: list[Any],
    n_boot: int = 1000,
    V_floor: float = 0.05,
    rho_processing: float = -0.5,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run the refined diagnostic on one cell's eval logs.

    Returns a dict containing chi2, p_value, V, V_ci (bootstrap),
    rho, rho_ci (bootstrap), accuracy_by_position, mechanism (refined
    classifier), n_runs, n_choices.
    """
    rows = _iter_score_rows(eval_logs)
    if not rows:
        raise ValueError("no permuted scores found in eval logs")

    k = max((r["n_choices"] or 0) for r in rows)
    if k <= 1:
        raise ValueError(f"need k >= 2 choices, got {k}")

    table = _build_contingency(rows, k)
    chi2, p, dof, V = _chi2_v_p(table)
    accs = _accuracy_by_position(table)
    rho = _spearman_rho(accs)
    rho_lo, rho_hi = bootstrap_rho_ci(rows, k, n_boot=n_boot)

    # Bootstrap V CI (reuse the same row resample protocol)
    rng = random.Random(20260630)
    n = len(rows)
    v_samples = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        t = _build_contingency(sample, k)
        _, _, _, v = _chi2_v_p(t)
        v_samples.append(v)
    v_arr = np.array(v_samples)
    V_lo, V_hi = float(np.percentile(v_arr, 2.5)), float(np.percentile(v_arr, 97.5))

    mechanism = classify(V, p, rho, V_floor, rho_processing, alpha)

    return {
        "chi2": chi2,
        "p_value": p,
        "dof": dof,
        "V": V,
        "V_ci": [V_lo, V_hi],
        "rho": rho,
        "rho_ci": [rho_lo, rho_hi],
        "accuracy_by_position": {str(i): a for i, a in enumerate(accs)},
        "mechanism": mechanism,
        "n_runs": len(rows),
        "n_choices": k,
        "n_boot": n_boot,
        "classifier_params": {
            "V_floor": V_floor,
            "rho_processing": rho_processing,
            "alpha": alpha,
        },
    }


def diagnose_matrix(matrix: dict[str, dict[str, dict]]) -> dict[str, dict[str, dict]]:
    """Apply refined classifier to a full sweep matrix (already-loaded
    bias_report cells).

    Doesn't recompute from raw logs — instead uses the cell's stored
    fields (`effect_size`, `p_value`, `accuracy_by_correct_position`)
    and computes ρ from the stored per-position accuracies. Adds
    `mechanism_refined` to each cell. Use `diagnose_cell` directly if
    you need bootstrap CI on ρ — that requires raw logs.
    """
    out: dict[str, dict[str, dict]] = {}
    for vendor, subjects in matrix.items():
        out[vendor] = {}
        for subject, cell in subjects.items():
            accs_by_pos = cell.get("accuracy_by_correct_position", {})
            k = cell.get("n_choices", 0)
            accs = [
                accs_by_pos.get(str(i), accs_by_pos.get(i, float("nan")))
                for i in range(k)
            ]
            rho = _spearman_rho(accs)
            mechanism = classify(
                V=cell.get("effect_size", 0.0),
                p_value=cell.get("p_value", 1.0),
                rho=rho,
            )
            enriched = dict(cell)
            enriched["rho"] = rho
            enriched["mechanism_refined"] = mechanism
            out[vendor][subject] = enriched
    return out
