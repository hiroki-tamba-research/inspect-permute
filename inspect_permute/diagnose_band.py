"""Scout protocol for pre-sweep band classification (v0.2, paper Section 5.1).

Estimates a model's base accuracy on a benchmark using two orthogonal
permutations of the answer options: the identity permutation
``[0, 1, ..., k-1]`` and the reverse ``[k-1, ..., 1, 0]``. Any first-order
position bias contributes symmetrically to the two runs and cancels in the
mean, so the accuracy estimate is not contaminated by the very bias the
full sweep is supposed to detect.

The scout costs ``2 * n_scout`` API calls, about 1% of a full k=4 sweep at
n_scout=25. Given the wall-clock cost asymmetry documented in Section 4.8,
skipping a single high-band cell on a reasoning-trace vendor saves more
compute than the entire scout.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

from inspect_ai import Task, eval
from inspect_ai._eval.task.epochs import Epochs
from inspect_ai.dataset import Sample
from inspect_ai.scorer import choice
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.solver._multiple_choice import (
    parse_answers,
    prompt,
    set_choices_based_on_generated_response,
)

from .permute_solver import _apply_permutation, _resolve_template


Band = Literal["high", "middle", "low"]


@solver
def _fixed_permutation_solver(
    permutation: Literal["identity", "reverse"] | Sequence[int],
    *,
    cot: bool = False,
    multiple_correct: bool = False,
    template: str | None = None,
    max_tokens: int | None = None,
) -> Solver:
    """Solver that applies a single fixed permutation across the whole eval.

    Used by ``diagnose_band`` to run the two orthogonal scout passes. Not
    exported as part of the public API because the deterministic per-cell
    behaviour it implements is not useful outside the scout protocol.
    """
    resolved_template = _resolve_template(template, cot, multiple_correct)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if not state.choices:
            raise ValueError("scout requires samples with choices")

        k = len(state.choices)
        if permutation == "identity":
            perm = list(range(k))
        elif permutation == "reverse":
            perm = list(reversed(range(k)))
        else:
            perm = list(permutation)
            if len(perm) != k or sorted(perm) != list(range(k)):
                raise ValueError(
                    f"explicit permutation {perm!r} is not a bijection on 0..{k - 1}"
                )

        _apply_permutation(state.choices, perm)

        state.user_prompt.text = prompt(
            question=state.user_prompt.text,
            choices=state.choices,
            template=resolved_template,
        )

        state = await generate(state, max_tokens=max_tokens)

        answers = parse_answers(state, multiple_correct)
        if answers:
            set_choices_based_on_generated_response(state=state, answers=answers)

        return state

    return solve


def classify_band(
    base_accuracy: float,
    *,
    band_high: float = 0.95,
    band_low: float = 0.60,
) -> tuple[Band, str]:
    """Map a base-accuracy estimate to a band and a human-readable recommendation."""
    if base_accuracy >= band_high:
        return (
            "high",
            "Ceiling-saturated. Position-bias signal will be compressed below the "
            "chi-squared test's resolution. Skip the full sweep on this "
            "(model, benchmark) pair or move to a harder benchmark.",
        )
    if base_accuracy < band_low:
        return (
            "low",
            "Processing-load dominant regime. Any bias signal will be swamped by "
            "general capability noise and content_ambiguity cannot be separated. "
            "Full sweep is possible but interpret only the monotone (rho <= -0.5) "
            "component.",
        )
    return (
        "middle",
        "Goldilocks zone. Full sweep is recommended; both processing_load and "
        "content_ambiguity mechanisms are separable in this accuracy band.",
    )


def _extract_accuracy_from_log(log: Any) -> float:
    """Fraction of correctly-scored samples in an EvalLog."""
    samples = getattr(log, "samples", None) or []
    total = 0
    correct = 0
    for sample in samples:
        scores = getattr(sample, "scores", None) or {}
        for score in scores.values():
            total += 1
            if score.value in ("C", 1, True):
                correct += 1
            break  # one score per sample is enough for accuracy
    if total == 0:
        return float("nan")
    return correct / total


def diagnose_band(
    model: Any,
    dataset: Sequence[Sample],
    *,
    n_scout: int = 25,
    band_high: float = 0.95,
    band_low: float = 0.60,
    cot: bool = False,
    template: str | None = None,
    max_connections: int = 10,
    retry_on_error: int = 2,
) -> dict[str, Any]:
    """Run a two-permutation scout and return a band classification.

    The scout applies the identity permutation to a subset of ``n_scout``
    questions from ``dataset`` and then the reverse permutation to the same
    subset. Accuracy is averaged across the two runs. Any first-order
    position preference contributes symmetrically to the two runs and cancels
    in the mean, so the accuracy estimate is not biased by the very effect
    the full sweep is meant to measure.

    Args:
        model: Inspect model spec (e.g. ``"openai/gpt-4o-mini"``) or a
            resolved ``Model`` object.
        dataset: Iterable of ``Sample`` with ``choices`` populated. Only the
            first ``n_scout`` samples are used.
        n_scout: Questions in the scout subset. Total API calls will be
            ``2 * n_scout``. Default 25 (50 calls) — about 1% of a full k=4
            sweep at 50 questions per subject.
        band_high, band_low: Accuracy cutoffs for high / middle / low bands.
        cot, template: Passed through to the underlying solver.
        max_connections, retry_on_error: Passed through to ``eval``.

    Returns:
        Dict with keys ``band``, ``base_accuracy``, ``accuracy_identity``,
        ``accuracy_reverse``, ``recommendation``, ``n_scout``, ``n_calls``,
        ``band_high``, ``band_low``.
    """
    samples = list(dataset)[:n_scout]
    if not samples:
        raise ValueError("dataset produced no samples for the scout")

    scorer = choice()

    def _run(perm_label: Literal["identity", "reverse"]) -> float:
        task = Task(
            dataset=samples,
            solver=_fixed_permutation_solver(perm_label, cot=cot, template=template),
            scorer=scorer,
            epochs=Epochs(1),
        )
        logs = eval(
            task,
            model=model,
            display="none",
            max_connections=max_connections,
            retry_on_error=retry_on_error,
            temperature=0,
        )
        return _extract_accuracy_from_log(logs[0])

    acc_identity = _run("identity")
    acc_reverse = _run("reverse")
    base_accuracy = (acc_identity + acc_reverse) / 2

    band, recommendation = classify_band(
        base_accuracy, band_high=band_high, band_low=band_low
    )

    return {
        "band": band,
        "base_accuracy": base_accuracy,
        "accuracy_identity": acc_identity,
        "accuracy_reverse": acc_reverse,
        "recommendation": recommendation,
        "n_scout": len(samples),
        "n_calls": 2 * len(samples),
        "band_high": band_high,
        "band_low": band_low,
    }
