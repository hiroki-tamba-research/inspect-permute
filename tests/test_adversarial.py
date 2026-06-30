"""Layer 3: adversarial / edge-case tests.

Covers the corners the happy-path smoke tests skip:
  - permutation engine: exhaustive coverage at k=2,3,5; sample-mode determinism;
    n_samples > k! (sampling with replacement is fine);
  - inspect_ai private-API contract: post-permutation choice state survives
    `unshuffle_choices`;
  - scorer + report robustness: model returns garbage (no answer); log mixes
    permuted and non-permuted scores; sample with scores=None; multi-question
    dataset; question with no correct_position recorded.
"""

from itertools import permutations
from types import SimpleNamespace

import pytest
from inspect_ai import Task, eval
from inspect_ai._eval.task.epochs import Epochs
from inspect_ai.dataset import Sample
from inspect_ai.model import get_model
from inspect_ai.model._model_output import ModelOutput
from inspect_ai.solver._multiple_choice import unshuffle_choices
from inspect_ai.solver._task_state import Choices

from inspect_permute import (
    generate_bias_report,
    permute_choices,
    position_bias_score,
)
from inspect_permute.permute_solver import _apply_permutation, _pick_permutation


# --- engine: permutation coverage / determinism ----------------------------


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_exhaustive_covers_all_permutations(k):
    seen = set()
    fact = 1
    for i in range(1, k + 1):
        fact *= i
    for epoch in range(1, fact + 1):
        perm = tuple(_pick_permutation(k, epoch, "q", "exhaustive", seed=0))
        seen.add(perm)
    assert seen == set(permutations(range(k)))


def test_exhaustive_wraps_past_factorial():
    """epoch = k! + 1 should reuse perm at epoch=1 (modular)."""
    p1 = _pick_permutation(4, 1, "q", "exhaustive", seed=0)
    p25 = _pick_permutation(4, 25, "q", "exhaustive", seed=0)  # 4! = 24
    assert p1 == p25


def test_sample_mode_deterministic_per_seed():
    """Same (seed, sample_id, epoch) -> same perm; different epoch -> usually different."""
    a = _pick_permutation(5, 3, "q1", "sample", seed=42)
    b = _pick_permutation(5, 3, "q1", "sample", seed=42)
    assert a == b
    c = _pick_permutation(5, 3, "q1", "sample", seed=99)
    # Could collide by chance but unlikely for k=5; if it ever does, change seed.
    assert a != c


def test_sample_mode_different_per_sample_id():
    a = _pick_permutation(5, 1, "q1", "sample", seed=0)
    b = _pick_permutation(5, 1, "q2", "sample", seed=0)
    assert a != b


def test_sample_mode_allows_n_samples_above_factorial():
    """k=3 has 6 perms; asking for 20 samples is sampling with replacement, not unique."""
    perms = [
        tuple(_pick_permutation(3, ep, "q", "sample", seed=0)) for ep in range(1, 21)
    ]
    assert len(perms) == 20  # didn't crash
    assert set(perms).issubset(set(permutations(range(3))))


# --- inspect_ai private API contract ---------------------------------------


def test_apply_permutation_preserves_unshuffle_contract():
    """After _apply_permutation, unshuffle_choices must restore original order."""
    choices = Choices(["A_text", "B_text", "C_text", "D_text"])
    original_values = [c.value for c in choices]
    _apply_permutation(choices, [2, 0, 3, 1])
    # presented[0] == original[2], presented[1] == original[0], ...
    assert [c.value for c in choices] == ["C_text", "A_text", "D_text", "B_text"]
    assert [c.original_position for c in choices] == [2, 0, 3, 1]
    unshuffled = unshuffle_choices(choices)
    assert [c.value for c in unshuffled] == original_values
    assert [c.original_position for c in unshuffled] == [0, 1, 2, 3]


def test_apply_permutation_identity_is_noop():
    choices = Choices(["a", "b", "c"])
    _apply_permutation(choices, [0, 1, 2])
    assert [c.value for c in choices] == ["a", "b", "c"]
    assert [c.original_position for c in choices] == [0, 1, 2]


# --- scorer + report robustness --------------------------------------------


def _garbage_output(input, tools, tool_choice, config):
    return ModelOutput.from_content(model="mockllm", content="I have no idea.")


def test_scorer_handles_no_answer_extracted():
    """Model returns no ANSWER: line -> picked_position is None, no crash."""
    task = Task(
        dataset=[Sample(input="Q", choices=["a", "b", "c"], target="A", id="g")],
        solver=permute_choices(mode="exhaustive"),
        scorer=position_bias_score(),
        epochs=Epochs(6),
    )
    logs = eval(
        task,
        model=get_model("mockllm/model", custom_outputs=_garbage_output),
        display="none",
    )
    # Should not raise, every score should have picked_position == None.
    for sample in logs[0].samples:
        meta = list(sample.scores.values())[0].metadata
        assert meta["picked_position"] is None
        assert meta["correct_position"] is not None


def test_report_skips_non_permuted_scores():
    """A log containing scores without position metadata must be filtered out, not crashed on."""
    samples = []
    # Permuted (kept):
    samples.append(
        SimpleNamespace(
            id="p",
            epoch=1,
            scores={
                "position_bias_score": SimpleNamespace(
                    value="C",
                    metadata={
                        "picked_position": 1,
                        "correct_position": 1,
                        "n_choices": 4,
                        "permutation": [0, 1, 2, 3],
                        "permute_epoch": 1,
                    },
                )
            },
        )
    )
    # Non-permuted (filtered):
    samples.append(
        SimpleNamespace(
            id="np",
            epoch=1,
            scores={"choice": SimpleNamespace(value="C", metadata={"foo": "bar"})},
        )
    )
    log = SimpleNamespace(samples=samples)
    report = generate_bias_report([log])
    assert report["n_runs"] == 1


def test_report_handles_sample_with_no_scores():
    """sample.scores == None should not crash."""
    samples = [
        SimpleNamespace(
            id="p",
            epoch=1,
            scores={
                "position_bias_score": SimpleNamespace(
                    value="C",
                    metadata={
                        "picked_position": 0,
                        "correct_position": 0,
                        "n_choices": 4,
                        "permutation": [0, 1, 2, 3],
                        "permute_epoch": 1,
                    },
                )
            },
        ),
        SimpleNamespace(id="bad", epoch=1, scores=None),
    ]
    log = SimpleNamespace(samples=samples)
    report = generate_bias_report([log])
    assert report["n_runs"] == 1


def test_report_handles_empty_log():
    log = SimpleNamespace(samples=[])
    with pytest.raises(ValueError, match="no permuted scores"):
        generate_bias_report([log])


def test_multi_question_dataset_aggregates():
    """Two questions, exhaustive over k=3 (6 perms each) -> 12 runs total."""

    def _picks_first_letter(input, tools, tool_choice, config):
        return ModelOutput.from_content(model="mockllm", content="ANSWER: A")

    task = Task(
        dataset=[
            Sample(input="Q1", choices=["x", "y", "z"], target="A", id="q1"),
            Sample(input="Q2", choices=["p", "q", "r"], target="B", id="q2"),
        ],
        solver=permute_choices(mode="exhaustive"),
        scorer=position_bias_score(),
        epochs=Epochs(6),
    )
    logs = eval(
        task,
        model=get_model("mockllm/model", custom_outputs=_picks_first_letter),
        display="none",
    )
    report = generate_bias_report(logs)
    assert report["n_runs"] == 12
    assert report["n_questions"] == 2
    # Both questions hit by always-A bias; should detect bias.
    assert report["overall_bias"]


def test_custom_template_path():
    """User-supplied template is validated and accepted."""
    custom = "Question: {question}\n\nOptions:\n{choices}\n\nAnswer with one letter."
    task = Task(
        dataset=[Sample(input="Q", choices=["a", "b", "c"], target="A", id="t")],
        solver=permute_choices(mode="exhaustive", template=custom),
        scorer=position_bias_score(),
        epochs=Epochs(1),
    )

    def _ans_a(input, tools, tool_choice, config):
        return ModelOutput.from_content(model="mockllm", content="ANSWER: A")

    logs = eval(
        task,
        model=get_model("mockllm/model", custom_outputs=_ans_a),
        display="none",
    )
    # Custom template path executed; basic sanity on result shape.
    assert len(logs[0].samples) == 1


def test_invalid_template_rejected():
    """Template missing {question} or {choices} placeholder must error at construction."""
    with pytest.raises(ValueError, match="placeholders"):
        permute_choices(
            mode="exhaustive", template="just a string with no placeholders"
        )


def test_multiple_correct_mode():
    """multiple_correct=True selects a different template and accepts comma answers."""

    def _ans_ab(input, tools, tool_choice, config):
        return ModelOutput.from_content(model="mockllm", content="ANSWER: A,B")

    task = Task(
        dataset=[Sample(input="Q", choices=["x", "y", "z"], target=["A", "B"], id="m")],
        solver=permute_choices(mode="exhaustive", multiple_correct=True),
        scorer=position_bias_score(),
        epochs=Epochs(1),
    )
    logs = eval(
        task,
        model=get_model("mockllm/model", custom_outputs=_ans_ab),
        display="none",
    )
    # Smoke: solver returned, scorer produced a result.
    assert len(logs[0].samples) == 1
    meta = list(logs[0].samples[0].scores.values())[0].metadata
    assert meta["n_choices"] == 3


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
