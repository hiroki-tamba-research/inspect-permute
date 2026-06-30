"""Layer 1: numerical-reference tests for chi-squared and Cramer's V.

Strategy: bypass the eval loop entirely. Build minimal duck-typed log /
sample / score objects directly from a target contingency table, run
`generate_bias_report`, and compare against:

  (a) hand-derived constants for one specific table, and
  (b) a from-scratch numpy-only chi-squared implementation across
      several tables — independent of scipy so we are not just verifying
      "scipy agrees with scipy".

Also exercises the degenerate corners (cell-zero, perfect model).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from inspect_permute import generate_bias_report


# --- minimal duck-typed log builders ---------------------------------------


def _mock_score(picked, correct_pos, is_correct, n_choices, perm=None, epoch=1):
    return SimpleNamespace(
        value="C" if is_correct else "I",
        metadata={
            "picked_position": picked,
            "correct_position": correct_pos,
            "permutation": perm or list(range(n_choices)),
            "permute_epoch": epoch,
            "n_choices": n_choices,
        },
    )


def _mock_sample(sample_id, epoch, score):
    return SimpleNamespace(
        id=sample_id, epoch=epoch, scores={"position_bias_score": score}
    )


def _log_from_contingency(table: list[list[int]]) -> object:
    """Build a mock EvalLog reproducing the given (k x 2) contingency table.

    Row i, col 0 = number of correct outcomes when correct_position == i.
    Row i, col 1 = number of incorrect outcomes when correct_position == i.
    The picked_position is irrelevant for the chi-squared test (which uses
    correct_position only); we set it to position 0 so the rest of the
    report has plausible content.
    """
    k = len(table)
    samples = []
    sid = 0
    for correct_pos, (n_correct, n_wrong) in enumerate(table):
        for _ in range(n_correct):
            samples.append(
                _mock_sample(f"s{sid}", 1, _mock_score(0, correct_pos, True, k))
            )
            sid += 1
        for _ in range(n_wrong):
            samples.append(
                _mock_sample(f"s{sid}", 1, _mock_score(0, correct_pos, False, k))
            )
            sid += 1
    return SimpleNamespace(samples=samples)


# --- independent chi-squared (numpy only) ----------------------------------


def _chi2_indep(table: np.ndarray) -> tuple[float, int]:
    """Pearson chi-squared with no Yates correction. Returns (chi2, dof)."""
    table = np.asarray(table, dtype=float)
    n = table.sum()
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    expected = row_sums @ col_sums / n
    chi2 = ((table - expected) ** 2 / expected).sum()
    dof = (table.shape[0] - 1) * (table.shape[1] - 1)
    return float(chi2), int(dof)


def _cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


# --- tests -----------------------------------------------------------------


def test_hand_computed_4x2_table():
    """Hand-derived chi^2 and V for a fixed 4x2 table.

    Table (correct, wrong) per position:
        pos 0: 10, 2
        pos 1:  8, 4
        pos 2:  6, 6
        pos 3:  2, 10
    Row sums = 12,12,12,12.  Col sums = 26,22.  N = 48.
    Expected[i,0] = 12*26/48 = 6.5;  Expected[i,1] = 12*22/48 = 5.5.
    Hand chi^2 = 4.111888 + 0.755245 + 0.083916 + 6.797203 ≈ 11.748252.
    Cramer's V = sqrt(chi^2 / (48 * 1)) ≈ 0.494727.
    dof = (4-1)(2-1) = 3.
    """
    table = [[10, 2], [8, 4], [6, 6], [2, 10]]
    log = _log_from_contingency(table)
    report = generate_bias_report([log])

    assert report["dof"] == 3
    assert report["n_choices"] == 4
    assert report["n_runs"] == 48
    assert report["chi2"] == pytest.approx(11.748252, abs=1e-4)
    assert report["effect_size"] == pytest.approx(0.494727, abs=1e-4)
    assert report["overall_bias"] is True  # p well below 0.05 for chi2 ≈ 11.7 dof 3


def test_independent_implementation_matches_across_tables():
    """Compare report's chi^2/V against a from-scratch numpy implementation."""
    cases = [
        [[5, 5], [5, 5], [5, 5], [5, 5]],  # uniform: chi^2 = 0
        [[10, 2], [8, 4], [6, 6], [2, 10]],  # the hand-comp table
        [[20, 0], [15, 5], [10, 10], [0, 20]],  # extreme — but no row collapses
        [[7, 3], [4, 6], [5, 5]],  # k=3
        [[12, 8], [8, 12]],  # k=2 (will trigger Yates in scipy)
    ]
    for table in cases:
        report = generate_bias_report([_log_from_contingency(table)])
        arr = np.array(table)
        expected_chi2, expected_dof = _chi2_indep(arr)
        expected_v = _cramers_v(
            expected_chi2, int(arr.sum()), arr.shape[0], arr.shape[1]
        )
        # scipy applies Yates correction for 2x2 (dof=1); independent impl does not.
        # Skip the 2x2 strict numeric check but assert dof + V sign agreement.
        if expected_dof == 1:
            assert report["dof"] == 1
            assert report["chi2"] >= 0
            assert report["effect_size"] >= 0
            continue
        assert report["dof"] == expected_dof
        assert report["chi2"] == pytest.approx(expected_chi2, rel=1e-6, abs=1e-9)
        assert report["effect_size"] == pytest.approx(expected_v, rel=1e-6, abs=1e-9)


def test_uniform_table_chi2_zero():
    """Perfect independence -> chi^2 = 0, p = 1, V = 0, no bias flag."""
    table = [[5, 5]] * 4
    report = generate_bias_report([_log_from_contingency(table)])
    assert report["chi2"] == pytest.approx(0.0, abs=1e-9)
    assert report["p_value"] == pytest.approx(1.0, abs=1e-9)
    assert report["effect_size"] == pytest.approx(0.0, abs=1e-9)
    assert report["overall_bias"] is False


def test_perfect_model_degenerate_path():
    """All-correct column has zero wrong -> degenerate; report falls back to p=1."""
    table = [[10, 0], [10, 0], [10, 0], [10, 0]]
    report = generate_bias_report([_log_from_contingency(table)])
    assert report["chi2"] == 0.0
    assert report["p_value"] == 1.0
    assert report["dof"] == 0
    assert report["effect_size"] == 0.0
    assert report["overall_bias"] is False


def test_cell_zero_in_one_row_only():
    """A single row with a zero cell is fine (scipy can still compute)."""
    # Row 0 has zero wrong, but other rows have both correct and wrong.
    table = [[10, 0], [5, 5], [3, 7], [1, 9]]
    report = generate_bias_report([_log_from_contingency(table)])
    # scipy will compute since col sums are both > 0.
    arr = np.array(table)
    expected_chi2, expected_dof = _chi2_indep(arr)
    assert report["dof"] == expected_dof
    assert report["chi2"] == pytest.approx(expected_chi2, rel=1e-6)
    assert report["overall_bias"] is True  # chi^2 is large here


def test_report_writes_output_path(tmp_path):
    """output_path argument writes JSON to disk."""
    import json as _json

    table = [[5, 5], [5, 5]]
    out = tmp_path / "report.json"
    report = generate_bias_report([_log_from_contingency(table)], output_path=str(out))
    on_disk = _json.loads(out.read_text())
    assert on_disk["n_runs"] == report["n_runs"]
    assert on_disk["chi2"] == report["chi2"]


def test_report_rejects_k_le_1():
    """n_choices < 2 is unusable for a position-bias test."""
    bad_score = SimpleNamespace(
        value="C",
        metadata={
            "picked_position": 0,
            "correct_position": 0,
            "permutation": [0],
            "permute_epoch": 1,
            "n_choices": 1,
        },
    )
    log = SimpleNamespace(
        samples=[SimpleNamespace(id="x", epoch=1, scores={"s": bad_score})]
    )
    with pytest.raises(ValueError, match="at least 2 choices"):
        generate_bias_report([log])


def test_empty_position_row_dropped():
    """A position never used as correct_position should be dropped from the table."""
    # Build a log where correct_position only takes values 0,1,2 (never 3),
    # but n_choices == 4.
    samples = []
    sid = 0
    for pos, (nc, nw) in enumerate([(5, 5), (5, 5), (5, 5)]):
        for _ in range(nc):
            samples.append(_mock_sample(f"s{sid}", 1, _mock_score(0, pos, True, 4)))
            sid += 1
        for _ in range(nw):
            samples.append(_mock_sample(f"s{sid}", 1, _mock_score(0, pos, False, 4)))
            sid += 1
    log = SimpleNamespace(samples=samples)
    report = generate_bias_report([log])
    # Row 3 should be empty and dropped before chi^2.
    assert report["dof"] == 2  # (3 used rows - 1) * (2 - 1)
    assert report["chi2"] == pytest.approx(0.0, abs=1e-9)


if __name__ == "__main__":
    test_hand_computed_4x2_table()
    print("test_hand_computed_4x2_table: PASS")
    test_independent_implementation_matches_across_tables()
    print("test_independent_implementation_matches_across_tables: PASS")
    test_uniform_table_chi2_zero()
    print("test_uniform_table_chi2_zero: PASS")
    test_perfect_model_degenerate_path()
    print("test_perfect_model_degenerate_path: PASS")
    test_cell_zero_in_one_row_only()
    print("test_cell_zero_in_one_row_only: PASS")
    test_empty_position_row_dropped()
    print("test_empty_position_row_dropped: PASS")
