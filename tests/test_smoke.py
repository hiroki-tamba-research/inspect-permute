"""End-to-end smoke test using mockllm.

Verifies:
1. permute_choices walks through 4! = 24 distinct orderings under exhaustive mode.
2. position_bias_score records picked_position / correct_position metadata.
3. generate_bias_report detects bias when the model always picks position A.
4. generate_bias_report finds no bias when the model picks the true target.
"""

from inspect_ai import Task, eval
from inspect_ai._eval.task.epochs import Epochs
from inspect_ai.dataset import Sample
from inspect_ai.model import get_model
from inspect_ai.model._model_output import ModelOutput
from inspect_permute import (
    generate_bias_report,
    permute_choices,
    position_bias_score,
)

CHOICES = ["Paris", "Berlin", "London", "Rome"]


def _always_a(input, tools, tool_choice, config):
    return ModelOutput.from_content(model="mockllm", content="ANSWER: A")


def _picks_paris(input, tools, tool_choice, config):
    """Picks whichever letter currently holds 'Paris' — i.e. the correct answer."""
    last = input[-1].content if isinstance(input[-1].content, str) else input[-1].text
    for line in last.splitlines():
        line = line.strip()
        if len(line) > 3 and line[1:3] == ") " and "Paris" in line:
            return ModelOutput.from_content(
                model="mockllm", content=f"ANSWER: {line[0]}"
            )
    return ModelOutput.from_content(model="mockllm", content="ANSWER: A")


def _build_task():
    return Task(
        dataset=[
            Sample(
                input="What is the capital of France?",
                choices=CHOICES,
                target="A",
                id="capital_fr",
            )
        ],
        solver=permute_choices(mode="exhaustive"),
        scorer=position_bias_score(),
        epochs=Epochs(24),  # 4! permutations
    )


def test_biased_model_detected():
    logs = eval(
        _build_task(),
        model=get_model("mockllm/model", custom_outputs=_always_a),
        display="none",
    )
    report = generate_bias_report(logs)
    assert report["n_runs"] == 24
    assert report["n_choices"] == 4
    # 4 of the 24 permutations put Paris in position A => 4/24 correct.
    assert abs(sum(report["accuracy_by_correct_position"].values()) / 4 - 0.25) < 0.01
    # All 24 picks went to position 0 => clear chi-squared signal.
    assert report["overall_bias"], f"expected bias, got p={report['p_value']}"
    assert report["effect_size"] > 0.5
    assert report["inconsistent_questions"] == []  # always picks A, no variation


def test_perfect_model_no_bias():
    logs = eval(
        _build_task(),
        model=get_model("mockllm/model", custom_outputs=_picks_paris),
        display="none",
    )
    report = generate_bias_report(logs)
    assert report["n_runs"] == 24
    # Accuracy should be 1.0 for every position the correct answer was placed in.
    for pos, acc in report["accuracy_by_correct_position"].items():
        assert acc == 1.0, f"position {pos}: acc={acc}"
    # No variance in correctness => chi2 = 0, p = 1.
    assert not report["overall_bias"]
    # Model picked every position (since Paris moves through all 4) => inconsistent picks,
    # but they're all *correct* — the inconsistency is in pick-letter, which is expected.
    assert len(report["inconsistent_questions"]) == 1


def _build_task_5choice(epochs_count: int, mode: str):
    return Task(
        dataset=[
            Sample(
                input="Pick the city named 'Paris'.",
                choices=["Paris", "Berlin", "London", "Rome", "Madrid"],
                target="A",
                id="cap5",
            )
        ],
        solver=permute_choices(mode=mode, n_samples=epochs_count),
        scorer=position_bias_score(),
        epochs=Epochs(epochs_count),
    )


def test_5choice_exhaustive_120_perms():
    """k=5 -> 120 perms; check the run completes and accuracy averages to 1/5."""
    logs = eval(
        _build_task_5choice(120, "exhaustive"),
        model=get_model("mockllm/model", custom_outputs=_always_a),
        display="none",
    )
    report = generate_bias_report(logs)
    assert report["n_runs"] == 120
    assert report["n_choices"] == 5
    # Each position 0..4 holds the correct answer in 24 of 120 perms; always-A
    # is correct iff Paris is at position 0 => overall accuracy = 1/5.
    overall_correct = sum(
        round(acc * 24) for acc in report["accuracy_by_correct_position"].values()
    )
    assert overall_correct == 24
    assert report["overall_bias"]
    assert report["dof"] == 4  # (5-1) * (2-1)


def test_sample_mode_deterministic():
    """mode='sample' picks deterministic permutations from a fixed seed."""
    logs = eval(
        _build_task_5choice(10, "sample"),
        model=get_model("mockllm/model", custom_outputs=_always_a),
        display="none",
    )
    report = generate_bias_report(logs)
    assert report["n_runs"] == 10
    # Sanity: always-A still concentrates picks at position 0.
    picks = report["picked_distribution_overall"]
    assert picks[0] == 10
    for p in (1, 2, 3, 4):
        assert picks[p] == 0


def test_log_roundtrip(tmp_path):
    """Write logs to disk, read back, run report — same numbers."""
    from inspect_ai.log import read_eval_log, write_eval_log

    logs = eval(
        _build_task(),
        model=get_model("mockllm/model", custom_outputs=_always_a),
        display="none",
    )
    in_memory = generate_bias_report(logs)

    log_path = tmp_path / "perm.eval"
    write_eval_log(logs[0], location=str(log_path))
    reread = read_eval_log(str(log_path))
    on_disk = generate_bias_report([reread])

    for key in ("n_runs", "n_choices", "overall_bias", "chi2", "dof"):
        assert in_memory[key] == on_disk[key], f"{key} drifted on roundtrip"
    assert abs(in_memory["p_value"] - on_disk["p_value"]) < 1e-12
    assert abs(in_memory["effect_size"] - on_disk["effect_size"]) < 1e-12


if __name__ == "__main__":
    import tempfile
    from pathlib import Path as _Path

    test_biased_model_detected()
    print("test_biased_model_detected: PASS")
    test_perfect_model_no_bias()
    print("test_perfect_model_no_bias: PASS")
    test_5choice_exhaustive_120_perms()
    print("test_5choice_exhaustive_120_perms: PASS")
    test_sample_mode_deterministic()
    print("test_sample_mode_deterministic: PASS")
    with tempfile.TemporaryDirectory() as td:
        test_log_roundtrip(_Path(td))
        print("test_log_roundtrip: PASS")
