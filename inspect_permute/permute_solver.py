"""Systematic answer-order permutation solver for position bias detection.

Drop-in replacement for `inspect_ai.solver.multiple_choice` that applies a
*deterministic* permutation per epoch instead of a single random shuffle. Pair
with `Epochs(k!)` (exhaustive) or `Epochs(n_samples)` (sampled) to cover the
permutation space per question.
"""

from itertools import permutations
from random import Random
from typing import Literal

from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.solver._multiple_choice import (
    MULTIPLE_ANSWER_TEMPLATE,
    MULTIPLE_ANSWER_TEMPLATE_COT,
    SINGLE_ANSWER_TEMPLATE,
    SINGLE_ANSWER_TEMPLATE_COT,
    parse_answers,
    prompt,
    set_choices_based_on_generated_response,
    valid_template,
)
from inspect_ai.solver._task_state import Choice, Choices
from inspect_ai.util import resource


def _apply_permutation(choices: Choices, perm: list[int]) -> None:
    """Reorder `choices` in place so position i holds the original choice at perm[i].

    Also updates each `Choice.original_position` so the standard `choice`
    scorer can still recover the un-shuffled order via `unshuffle_choices`.
    """
    originals = list(choices._choices)  # snapshot before mutation
    new_list: list[Choice] = []
    for presented_idx, original_idx in enumerate(perm):
        c = originals[original_idx]
        c.original_position = original_idx
        new_list.append(c)
    choices._choices = new_list


def _resolve_template(template: str | None, cot: bool, multiple_correct: bool) -> str:
    if template is not None:
        if not valid_template(template):
            raise ValueError(
                "template must contain '{question}' and '{choices}' placeholders"
            )
        return resource(template)
    if multiple_correct:
        return MULTIPLE_ANSWER_TEMPLATE_COT if cot else MULTIPLE_ANSWER_TEMPLATE
    return SINGLE_ANSWER_TEMPLATE_COT if cot else SINGLE_ANSWER_TEMPLATE


def _pick_permutation(
    k: int,
    epoch: int,
    sample_id: int | str,
    mode: Literal["exhaustive", "sample"],
    seed: int,
) -> list[int]:
    """Deterministic permutation for (sample, epoch)."""
    if mode == "exhaustive":
        all_perms = list(permutations(range(k)))
        return list(all_perms[(epoch - 1) % len(all_perms)])
    rng = Random(f"{seed}|{sample_id}|{epoch}")
    perm = list(range(k))
    rng.shuffle(perm)
    return perm


@solver
def permute_choices(
    *,
    mode: Literal["exhaustive", "sample"] = "exhaustive",
    n_samples: int = 10,
    cot: bool = False,
    multiple_correct: bool = False,
    template: str | None = None,
    max_tokens: int | None = None,
    seed: int = 0,
) -> Solver:
    """Run a multiple-choice eval with a deterministic permutation per epoch.

    Compose with `Epochs(N)` on the Task where N is `k!` for `mode="exhaustive"`
    or `n_samples` for `mode="sample"`. Each epoch presents the same question
    with a different answer ordering; bias is then estimated from the
    epoch-by-epoch results.

    Args:
        mode: "exhaustive" cycles through all k! orderings (recommended for
            k <= 5); "sample" draws `n_samples` deterministic random orderings.
        n_samples: Number of random orderings when mode="sample".
        cot, multiple_correct, template, max_tokens: As in `multiple_choice`.
        seed: Stream seed for mode="sample".

    Metadata recorded on `TaskState.metadata`:
        permutation: list[int] — permutation[i] = original position of the
            choice now presented at position i.
        permute_epoch: int — the epoch this permutation belongs to.
        permute_mode: str — the chosen mode.
    """
    resolved_template = _resolve_template(template, cot, multiple_correct)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if not state.choices:
            raise ValueError("permute_choices requires samples with choices")

        k = len(state.choices)
        perm = _pick_permutation(k, state.epoch, state.sample_id, mode, seed)

        _apply_permutation(state.choices, perm)

        state.metadata["permutation"] = perm
        state.metadata["permute_epoch"] = state.epoch
        state.metadata["permute_mode"] = mode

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
