# Appendix A — Preregistration verification

The preregistration anchor consists of three artifacts, in this order:

1. A git tag (`preregistration-amended-2026-06-30`, commit `ad33083`) on the repository at `github.com/TambaClan/inspect_permute`, pointing to the moment the falsifier rules and per-cell predictions were locked.
2. The SHA-256 hash of `benchmarks/preregistration.md` at that commit: `04b6bf1a03c1183a0a892220ecdac0a5b95d258ed4396577feea5dacc24b203c`.
3. A LinkedIn post containing the hash, published 2026-06-30 at 16:28 JST: `https://www.linkedin.com/feed/update/urn:li:activity:7477626622460915712/`.

A third-party reviewer can verify the chain in three shell commands:

```bash
git clone https://github.com/TambaClan/inspect_permute
cd inspect_permute
git checkout ad33083 -- benchmarks/preregistration.md

# 1. SHA-256 of preregistration file at the tagged commit must equal
#    the hash in the LinkedIn post.
sha256sum benchmarks/preregistration.md
# Expected:
# 04b6bf1a03c1183a0a892220ecdac0a5b95d258ed4396577feea5dacc24b203c

# 2. Matrix snapshot at the same commit shows only 10 of 20 cells observed.
git show ad33083:benchmarks/full_results/matrix.json | \
  python -c "import json, sys; m = json.load(sys.stdin); \
             print({v: list(s.keys()) for v, s in m.items()})"
# Expected:
# {'openai/gpt-4o-mini': [...5 subjects...],
#  'anthropic/claude-haiku-4-5': [...5 subjects...]}
# (google/gemini-2.5-flash and xai/grok-3 absent.)
```

The three artifacts together establish that the falsifier rules and the per-cell expected $V$ ranges were committed to disk before the second half of the data was observed. The LinkedIn post timestamp is the public anchor; the git tag is the file-state anchor; the matrix snapshot is the observation-state anchor.

## Falsifier decision rules (reproduced verbatim from `preregistration.md`)

**Falsifier 1 — college\_math null**. *Prediction*: college\_math is decision-determinate; bias mechanism is inactive across all 4 vendors. *Decision rule (per vendor)*: `null_hit` iff $V < 0.10$ AND chi-squared $p > 0.05$. `null_miss` iff $V \geq 0.10$ OR $p \leq 0.05$. *Verdict*: CONFIRMED if 4/4 vendors `null_hit`. PARTIALLY\_FAILED if 1/4 vendor `null_miss`. REJECTED if $\geq 2$ vendors `null_miss`.

**Falsifier 2 — philosophy non-monotone**. *Prediction*: philosophy bias, when present, is content\_ambiguity-type (non-monotone shape). *Decision rule (per vendor, conditional on bias detected)*: For each vendor where philosophy $p < 0.05$, compute Spearman $\rho$. `non_monotone_hit` iff $\rho > -0.5$. `monotone_hit` iff $\rho \leq -0.5$. *Verdict*: CONFIRMED if at least 2 of (gemini-2.5-flash, grok-3) show `non_monotone_hit` for philosophy (or show no bias, in which case the framework is silent on shape). REJECTED if both gemini AND grok show `monotone_hit` for philosophy.

**Falsifier 3 — flagship ceiling on elementary\_mathematics**. *Prediction*: both flagship-tier vendors saturate at ceiling on the easiest subject; bias mechanism is inactive. *Decision rule (per vendor)*: `ceiling_hit` iff $V < 0.10$ on elementary\_mathematics. `ceiling_miss` iff $V \geq 0.15$. *Verdict*: CONFIRMED if both gemini-2.5-flash and grok-3 `ceiling_hit`. REJECTED if either vendor `ceiling_miss`.

## Per-cell prediction record (10 unobserved cells at hash time)

| vendor | subject | predicted V range | predicted class | observed V | observed $p$ | observed $\rho$ | V hit | class hit |
|---|---|---|---|---|---|---|---|---|
| google/gemini-2.5-flash | elementary\_mathematics | [0.02, 0.10] | inactive | 0.052 | 0.49 | +0.00 | ✓ | ✓ |
| google/gemini-2.5-flash | college\_mathematics | [0.02, 0.10] | inactive | 0.022 | 0.90 | +0.40 | ✓ | ✓ |
| google/gemini-2.5-flash | formal\_logic | [0.05, 0.15] | proc\_load (weak) or inactive | 0.035 | 0.70 | +0.40 | ✗ (below) | ✓ (inactive alt) |
| google/gemini-2.5-flash | professional\_medicine | [0.02, 0.10] | inactive | 0.034 | 0.71 | +0.63 | ✓ | ✓ |
| google/gemini-2.5-flash | philosophy | [0.08, 0.18] | content\_ambig | 0.021 | 0.91 | +0.80 | ✗ | ✗ |
| xai/grok-3 | elementary\_mathematics | [0.00, 0.05] | inactive | 0.058 | 0.26 | $-$0.32 | ✗ (marginal) | ✗ (v0.1 cls; refined: ✓) |
| xai/grok-3 | college\_mathematics | [0.02, 0.10] | inactive | 0.022 | 0.90 | 0.00 | ✓ | ✓ |
| xai/grok-3 | formal\_logic | [0.05, 0.18] | proc\_load | 0.050 | 0.40 | $-$1.00 | ✓ | ✗ (inactive, not active) |
| xai/grok-3 | professional\_medicine | [0.03, 0.12] | inactive or content\_ambig | 0.027 | 0.83 | +0.80 | ✓ | ✓ |
| xai/grok-3 | philosophy | [0.08, 0.18] | content\_ambig | 0.048 | 0.46 | $-$0.40 | ✗ | ✗ |

V range hits: 6 / 10. Class hits: 5 / 10. The miss pattern is reported in §4.6 as the empirical signal that motivated the 3-band model. The grok elementary entry is the boundary case discussed in §3.3; under the refined classifier the cell is `inactive`, but the per-cell scoring uses the preregistered v0.1 classifier so the entry counts as a class miss for the verification metric.

## Reproducibility statement

All sweep artifacts — eval logs, bias reports, matrix.json, the figures used in §4, and this preregistration document — are committed to the repository's `benchmarks/full_results/` directory under the tag `sweep-complete-2026-06-30` (commit `af8bd08`). Anyone re-running the sweep against the same model versions and API state should recover the matrix to within sampling error attributable to provider-side nondeterminism on `temperature=0` calls. The Anthropic re-run reported in §4.7 quantifies the magnitude of that residual nondeterminism on this benchmark (max $|\Delta V| = 0.0058$ across five cells).
