# inspect_permute

Position-bias permutation testing for [Inspect AI](https://inspect.aisi.org.uk/) evaluations.

A drop-in replacement for `multiple_choice` that runs each question with a
*deterministic* answer permutation per epoch, plus a scorer that records the
per-position outcome and a chi-squared / Cramer's V report.

## Install

```bash
pip install inspect_permute
```

## Use

```python
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai._eval.task.epochs import Epochs
from inspect_permute import permute_choices, position_bias_score, generate_bias_report

task = Task(
    dataset=[Sample(input="Capital of France?",
                    choices=["Paris", "Berlin", "London", "Rome"],
                    target="A")],
    solver=permute_choices(mode="exhaustive"),  # cycles all 4! = 24 orderings
    scorer=position_bias_score(),
    epochs=Epochs(24),
)

logs = eval(task, model="openai/gpt-4o-mini")
report = generate_bias_report(logs, output_path="bias.json")
print(report["p_value"], report["effect_size"])
```

## Epochs contract

`permute_choices` uses `state.epoch` as its permutation slot. You must size
`Epochs(N)` to match the mode:

| mode | recommended `N` | what each epoch is |
|---|---|---|
| `"exhaustive"` (default) | `k!` (e.g. 24 for k=4, 120 for k=5) | a unique permutation; `N < k!` undersamples, `N > k!` wraps |
| `"sample"` | any `n_samples` | a deterministic random permutation seeded by `(seed, sample_id, epoch)` — fine to set above `k!` (sampling with replacement) |

Exhaustive is recommended for k <= 5. For larger k, switch to sample mode.

## Report fields

- `overall_bias`: `p_value < alpha` (default `alpha=0.05`).
- `p_value`, `chi2`, `dof`, `effect_size` (Cramer's V): chi-squared test of
  *accuracy independent of correct-answer position*.
- `accuracy_by_correct_position`: accuracy when the correct answer was placed
  at each presented position.
- `picked_distribution_overall` / `_when_wrong`: how often each position was
  chosen.
- `inconsistent_questions`: question IDs whose **selected presented position**
  varied across permutations. **EMPTY** for a perfectly position-biased model
  (always picks the same letter); **NON-EMPTY** for a content-following model
  (follows the correct answer as it moves). Read alongside per-position
  accuracy, not as a standalone "bad" signal.

## Statistical caveats

- chi-squared assumes expected cell counts are not too small (rule of thumb:
  >=5 per cell). With few questions and exhaustive mode, expected counts can
  drop below the threshold and the p-value becomes unreliable — inspect the
  raw `accuracy_by_correct_position` in that regime.
- 2x2 case (k=2): scipy applies Yates' continuity correction by default,
  which makes the test more conservative. Acknowledged in the test suite.

## Calibrate before you sweep — `diagnose_band` (v0.2)

The full permutation sweep is a large-scale eval (~24 API calls per question at k=4). Before spending that budget, run the scout:

```python
from inspect_permute import diagnose_band

result = diagnose_band("openai/gpt-4o-mini", dataset, n_scout=25)
print(result["band"], result["base_accuracy"])
# high   → benchmark saturated, skip the sweep
# middle → Goldilocks zone, full sweep is interpretable
# low    → processing-load dominant, content_ambiguity not separable
```

The scout applies **two orthogonal permutations** (identity + reverse) so any first-order position preference cancels in the mean — the accuracy estimate is not contaminated by the very bias the full sweep is supposed to detect. Total cost: `2 * n_scout` API calls (50 at the default), about 1% of a full k=4 sweep. See paper §5.1 and Section 3.1 for the design.

## Scope

Designed and tested for **single-correct** multiple-choice questions.
`multiple_correct=True` runs (the solver supports it for compatibility with
`multiple_choice`) are best-effort in v0.1: `is_correct` is exact, but the
position-bias chi-squared aggregates only the first position of each
correct/picked set. Treat multi-correct numbers as experimental.

## License

CC BY-NC-ND 4.0 — see [LICENSE](LICENSE).
