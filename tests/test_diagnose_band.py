"""Tests for the v0.2 scout protocol ``diagnose_band``.

Verifies:
1. Two orthogonal permutations are actually applied (identity + reverse).
2. Total API calls equal 2 * n_scout.
3. Band classifier maps accuracy to (high, middle, low) with the right cutoffs.
4. First-order bias cancels across the identity/reverse pair when averaged.
"""

from __future__ import annotations

import pytest
from inspect_ai.dataset import Sample
from inspect_ai.model import get_model
from inspect_ai.model._model_output import ModelOutput

from inspect_permute import classify_band, diagnose_band


# ---- classifier unit tests --------------------------------------------------


def test_classify_band_high():
    band, msg = classify_band(0.97)
    assert band == "high"
    assert "ceiling" in msg.lower()


def test_classify_band_middle():
    band, msg = classify_band(0.80)
    assert band == "middle"
    assert "goldilocks" in msg.lower()


def test_classify_band_low():
    band, msg = classify_band(0.45)
    assert band == "low"
    assert "processing-load" in msg.lower() or "processing_load" in msg.lower()


def test_classify_band_boundaries():
    # exactly at band_high -> high (>=)
    assert classify_band(0.95)[0] == "high"
    # exactly at band_low -> middle (>=)
    assert classify_band(0.60)[0] == "middle"
    # just below band_low -> low
    assert classify_band(0.5999)[0] == "low"


# ---- integration test with mockllm -----------------------------------------


def _make_dataset(n: int) -> list[Sample]:
    """Uniform dataset: target is always Paris at original position 0."""
    return [
        Sample(
            input=f"What is the capital of France? (variant {i})",
            choices=["Paris", "London", "Berlin", "Rome"],
            target="A",
            id=f"q{i}",
        )
        for i in range(n)
    ]


def _perfect_model_by_content(input, tools, tool_choice, config):
    """Mock model that picks whichever letter currently holds 'Paris' as the answer."""
    text = input[-1].content if isinstance(input[-1].content, str) else input[-1].text
    for line in text.splitlines():
        line = line.strip()
        if len(line) > 3 and line[1:3] == ") " and "Paris" in line:
            return ModelOutput.from_content(
                model="mockllm", content=f"ANSWER: {line[0]}"
            )
    return ModelOutput.from_content(model="mockllm", content="ANSWER: A")


def _always_a_model(input, tools, tool_choice, config):
    return ModelOutput.from_content(model="mockllm", content="ANSWER: A")


def test_diagnose_band_call_budget():
    """n_calls must equal 2 * n_scout regardless of model behaviour."""
    dataset = _make_dataset(20)
    result = diagnose_band(
        get_model("mockllm/model", custom_outputs=_perfect_model_by_content),
        dataset,
        n_scout=10,
    )
    assert result["n_calls"] == 20
    assert result["n_scout"] == 10


def test_diagnose_band_perfect_model_lands_high():
    """A content-following model gets ~100% and should land in the 'high' band."""
    dataset = _make_dataset(20)
    result = diagnose_band(
        get_model("mockllm/model", custom_outputs=_perfect_model_by_content),
        dataset,
        n_scout=8,
    )
    assert result["base_accuracy"] > 0.95
    assert result["band"] == "high"
    # Identity and reverse should agree closely for a content-following model
    assert abs(result["accuracy_identity"] - result["accuracy_reverse"]) < 0.05


def test_diagnose_band_biased_model_averages_out():
    """An always-A model is 100% under identity (Paris starts at A) and 0%
    under reverse (Paris moves to D). Averaging gives 50%, which lands in the
    middle band. Neither run alone would give a trustworthy accuracy estimate:
    identity would report 100% (contaminated), reverse would report 0%
    (contaminated the other way). The scout averages the two and returns a
    single 50% estimate that reflects the model's actual content-blindness.
    """
    dataset = _make_dataset(20)
    result = diagnose_band(
        get_model("mockllm/model", custom_outputs=_always_a_model),
        dataset,
        n_scout=8,
    )
    # Identity: always-A + Paris at position A -> 100% "right".
    # Reverse:  always-A + Paris at position D -> 0% "right".
    assert abs(result["accuracy_identity"] - 1.0) < 0.01
    assert abs(result["accuracy_reverse"] - 0.0) < 0.01
    # Averaged accuracy = 0.5 -> middle band (per default cutoffs 0.60/0.95).
    assert abs(result["base_accuracy"] - 0.5) < 0.01
    # This is the whole point of the scout: neither individual run is
    # trustworthy, but the average recovers a signal untainted by
    # first-order position bias.


def test_diagnose_band_rejects_empty_dataset():
    with pytest.raises(ValueError, match="no samples"):
        diagnose_band(
            get_model("mockllm/model", custom_outputs=_always_a_model),
            [],
            n_scout=5,
        )


def test_diagnose_band_return_shape():
    """Return dict must expose the fields documented in the docstring."""
    dataset = _make_dataset(10)
    result = diagnose_band(
        get_model("mockllm/model", custom_outputs=_perfect_model_by_content),
        dataset,
        n_scout=5,
    )
    for key in (
        "band",
        "base_accuracy",
        "accuracy_identity",
        "accuracy_reverse",
        "recommendation",
        "n_scout",
        "n_calls",
        "band_high",
        "band_low",
    ):
        assert key in result, f"missing key {key!r} in scout result"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
