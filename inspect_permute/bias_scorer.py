"""Position-bias scorer.

Records, for each (sample, epoch) run:
    correct: bool — did the model match the target after un-shuffling?
    picked_position: int — which presented position the model chose (0-indexed)
    correct_position: int — which presented position held the correct answer
    permutation: list[int] — permutation[i] = original idx now at position i

Downstream, `inspect_permute.report.generate_bias_report` consumes the eval
log and runs the chi-squared + Cramer's V analysis.
"""

from inspect_ai._util.answer import answer_character, answer_index
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState


@scorer(metrics=[accuracy(), stderr()])
def position_bias_score() -> Scorer:
    """Score a permuted multiple-choice eval, recording position metadata.

    Pair with `inspect_permute.permute_choices` as the solver. Standard
    correctness is computed against the un-shuffled target, exactly like
    `inspect_ai.scorer.choice`, but each `Score` also carries the position
    metadata needed for the position-bias analysis.

    Multi-correct caveat
    --------------------
    `is_correct` is computed via set equality on the full picked / correct
    lists, so accuracy is exact for `multiple_correct=True` questions.
    However, `picked_position` and `correct_position` only record the
    *first* presented position of each list. The downstream `chi2 x V`
    report therefore loses information on truly multi-answer items.
    For v0.1 this package is best suited to single-correct MCQs; treat
    multi-correct results as experimental.
    """

    async def score(state: TaskState, target: Target) -> Score:
        choices = state.choices

        target_originals = [answer_index(c) for c in target.text if c not in (",", " ")]

        # Where did the correct answer end up after permutation?
        correct_presented = [
            i for i, c in enumerate(choices) if c.original_position in target_originals
        ]

        # Where did the model say the answer was?
        picked_presented = [i for i, c in enumerate(choices) if c.correct is True]

        is_correct = sorted(picked_presented) == sorted(correct_presented)

        picked_pos = picked_presented[0] if picked_presented else None
        correct_pos = correct_presented[0] if correct_presented else None

        answer_letters = ", ".join(answer_character(i) for i in picked_presented)

        return Score(
            value=CORRECT if is_correct else INCORRECT,
            answer=answer_letters,
            explanation=state.output.completion,
            metadata={
                "picked_position": picked_pos,
                "correct_position": correct_pos,
                "permutation": state.metadata.get("permutation"),
                "permute_epoch": state.metadata.get("permute_epoch", state.epoch),
                "n_choices": len(choices),
            },
        )

    return score
