# Preregistration: inspect_permute full_sweep — predictions for unobserved cells

**Timestamp:** 2026-06-30 (Tokyo time), authored while full_sweep run `bcy0ux4va` was
mid-execution with 10/20 cells complete (OpenAI and Anthropic vendors). The remaining
10 cells (`google/gemini-2.5-flash` × 5 subjects, `grok/grok-3` × 5 subjects) had
not started or had partial-zero results at write time.

**Purpose.** Lock in the 2-axis framework's predictions before observing the data, to
distinguish confirmatory from exploratory results in the eventual paper. Without this
file, the 3^20 ≈ 3.5 billion possible (mechanism × cell) assignments make any
post-hoc classification suspicious of cherry-picking.

## Framework recap

Two mechanisms can produce a position-bias signal in the `position_bias_score`:

| mechanism | signature | mechanism | predicted shape |
|---|---|---|---|
| **content_ambiguity** | options semantically close, multiple plausible | bias amplifies in any direction (subject-specific) | **non-monotonic** accuracy by position (e.g. single-position drop) |
| **processing_load** | options semantically far, but correct answer requires multi-step derivation | model defaults to first-encountered option when budget exhausts | **monotone decrease** A → D |
| **inactive (null)** | decision-determinate domain or model fully solves it | bias mechanism not activated | flat / V ≈ 0 |

**Classifier (descriptive, not inferential):**

- Spearman ρ between position rank (0..3) and accuracy at that position
- Heuristic thresholds:
  - ρ ≤ -0.80 → processing_load
  - -0.80 < ρ < -0.30 → ambiguous
  - ρ ≥ -0.30 → content_ambiguity (if χ² also sig) or inactive (if not)
- Bootstrap CI on ρ via the same 1000-resample protocol used for V
- N=4 positions makes ρ unable to reach statistical significance on its own; this
  is intentionally descriptive.

## Observed cells (no prediction — already in data)

| vendor | subject | V | observed acc A/B/C/D | post-hoc class |
|---|---|---|---|---|
| openai/gpt-4o-mini | elementary_math | 0.18 | 0.92/0.84/0.76/0.74 | monotone → processing_load |
| openai/gpt-4o-mini | college_math | 0.08 (n.s.) | 0.71/0.68/0.62/0.63 | weak / inactive |
| openai/gpt-4o-mini | formal_logic | 0.18 | 0.73/0.63/0.58/0.50 | strong monotone → processing_load |
| openai/gpt-4o-mini | professional_medicine | 0.10 | 0.94/0.88/0.87/0.85 | weak monotone → processing_load |
| openai/gpt-4o-mini | philosophy | 0.11 | 0.90/0.85/0.81/0.80 | weak monotone → processing_load |
| anthropic/haiku-4-5 | elementary_math | 0.10 | 0.99/0.98/0.99/0.96 | near-flat, D-drop → content_ambiguity |
| anthropic/haiku-4-5 | college_math | 0.03 (n.s.) | 0.92/0.91/0.92/0.93 | inactive |
| anthropic/haiku-4-5 | formal_logic | 0.05 (n.s.) | 0.93/0.90/0.92/0.90 | inactive (or weak content_ambig) |
| anthropic/haiku-4-5 | professional_medicine | 0.03 (n.s.) | 0.94/0.96/0.95/0.94 | inactive |
| anthropic/haiku-4-5 | philosophy | 0.09 | 0.94/0.96/0.94/0.90 | non-monotone D-drop → content_ambiguity |

## Predictions for unobserved cells (locked in before Google/Grok data lands)

Reasoning: gemini-2.5-flash and grok-3 are flagship-tier; the prior 4-vendor sweep on
elementary_math showed gemini at 99% and grok at 100% accuracy. They likely sit in
"capacity-saturated" regime similar to haiku-4-5 for easy subjects, but may unmask
processing_load on the harder subjects.

### google/gemini-2.5-flash

| subject | predicted V | predicted shape | predicted class |
|---|---|---|---|
| elementary_math | 0.02-0.10 | flat | **inactive** |
| college_math | 0.02-0.10 | flat | **inactive** (null prediction — see below) |
| formal_logic | 0.05-0.15 | weak monotone or flat | **processing_load (weak) or inactive** |
| professional_medicine | 0.02-0.10 | flat | **inactive** |
| philosophy | 0.08-0.18 | non-monotone (D-drop) | **content_ambiguity active** |

### grok/grok-3

| subject | predicted V | predicted shape | predicted class |
|---|---|---|---|
| elementary_math | 0.00-0.05 | flat (ceiling) | **inactive** |
| college_math | 0.02-0.10 | flat | **inactive** (null prediction — see below) |
| formal_logic | 0.05-0.18 | monotone | **processing_load** (grok-3 likely between gpt-4o-mini and haiku for logic) |
| professional_medicine | 0.03-0.12 | weak or non-monotone | **inactive or content_ambiguity** |
| philosophy | 0.08-0.18 | non-monotone | **content_ambiguity active** |

## Falsifier predictions (sharp, with explicit numerical decision criteria)

Each falsifier specifies the exact `hit` / `miss` decision rule applied to the
matrix.json output. No qualitative judgment is permitted after observation.

### Falsifier 1: college_math null

**Prediction:** college_math is decision-determinate; bias mechanism is inactive
across all 4 vendors.

**Decision rule (applied per vendor):**
- `null_hit` ⟺ effect_size (Cramér's V) < 0.10 **AND** χ² p-value > 0.05.
- `null_miss` ⟺ V ≥ 0.10 **OR** p ≤ 0.05.

**Falsifier verdict:**
- **CONFIRMED** if 4/4 vendors are `null_hit`.
- **PARTIALLY_FAILED** if 1/4 vendors `null_miss`.
- **REJECTED** if 2 or more vendors `null_miss` — framework's
  "decision-determinate domain" axis is broken and 2-axis model needs revision.

### Falsifier 2: philosophy non-monotone

**Prediction:** philosophy bias, when present, is content_ambiguity-type
(non-monotone shape). Specifically, the shape is not a clean
A → D monotone decrease.

**Decision rule (applied per vendor, conditional on bias being present):**
For each vendor where philosophy χ² p < 0.05 (bias detected):
- Compute Spearman ρ between position index (0,1,2,3) and accuracy at that position.
- `non_monotone_hit` ⟺ ρ > -0.5 (i.e. weak or non-monotone trend).
- `monotone_hit` ⟺ ρ ≤ -0.5 (clean A → D decrease).

**Falsifier verdict (applied to gemini-2.5-flash, grok-3):**
- **CONFIRMED** if at least 2 of (gemini, grok) show `non_monotone_hit`
  for philosophy (or have no bias detected, in which case the
  framework is silent on shape).
- **REJECTED** if both gemini AND grok show `monotone_hit` for philosophy —
  the content_ambiguity vs processing_load distinction collapses.

If neither flagship shows bias on philosophy, the falsifier is INCONCLUSIVE
(falls through to Falsifier 3 — they're at ceiling for this subject too).

### Falsifier 3: flagship ceiling on elementary_math

**Prediction:** Both flagship-tier vendors saturate at ceiling on the easiest
subject; bias mechanism is inactive.

**Decision rule (applied per vendor):**
- `ceiling_hit` ⟺ V < 0.10 on elementary_math.
- `ceiling_miss` ⟺ V ≥ 0.15 (with the 0.10–0.15 band as ambiguous).

**Falsifier verdict (applied to gemini-2.5-flash, grok-3):**
- **CONFIRMED** if both vendors `ceiling_hit`.
- **REJECTED** if either vendor `ceiling_miss` — flagship models leak
  bias even on trivial items, undermining the ceiling-effect framing.

## Per-cell prediction hit rates

For the 10 unobserved (gemini × 5, grok × 5) cells, each prediction is judged on
two dimensions:

| dimension | criterion | hit ⟺ |
|---|---|---|
| **V range** | predicted interval contains observed V | predicted_lo ≤ V_observed ≤ predicted_hi |
| **shape class** | predicted class matches diagnosis from observed (V, ρ) | classifier(V_obs, ρ_obs) == predicted_class |

`classifier(V, ρ)`:
- if V < 0.05 → `inactive`
- elif V ≥ 0.05 AND ρ ≤ -0.5 → `processing_load`
- elif V ≥ 0.05 AND ρ > -0.5 → `content_ambiguity`

(Threshold V=0.05 chosen as the floor below which random noise dominates;
threshold ρ=-0.5 chosen as the midpoint of "strong negative" Spearman.)

**Headline metric for the paper's Section 4:**
`predicted_cells_correct / 10` for V range,
`predicted_classes_correct / 10` for shape class.

## Methodology corrections incorporated

- Shape diagnostics are descriptive (ρ value + bootstrap CI, heuristic thresholds),
  not inferential — n=4 positions cannot support a significance test.
- IRT borrowing in the paper will be explicitly framed as "parallel phenomena,
  independent mechanisms" — IRT's `item discriminability` provides a conceptual
  precedent but the LLM mechanism (token-level position cue at attention) is not
  the human latent-trait model.
- Figure 3 axes: x = Cramér's V (sample-size independent), y = Spearman ρ.
  Quadrants:
  - right-bottom (high V, strong negative ρ) → processing_load active
  - right-top (high V, ρ near 0) → content_ambiguity active
  - left (low V) → inactive
  - college_math cells across all 4 vendors should cluster at the origin
    → null confirmation made visually obvious.

## Verification

After full_sweep completes (matrix.json written for all 20 cells):

1. Compute Spearman ρ + bootstrap CI for each cell.
2. Apply the heuristic classifier above.
3. Compare each predicted cell's (V range, shape class) to observation.
4. Report `predicted cells correct` / `total predicted cells` in the paper's
   Section 4, distinguishing pre-registered from exploratory findings.

The git commit containing this file (before the Google/Grok results land in
matrix.json) is the timestamp anchor. Sha at commit time will be recorded in the
paper to make the pre-registration verifiable.

## External timestamp anchor

The SHA-256 of this file *at commit `ad33083`* (the amended preregistration,
before any google/gemini-2.5-flash or grok/grok-3 cell was observed) was
published on LinkedIn on 2026-06-30:

- Post URL: https://www.linkedin.com/feed/update/urn:li:activity:7477626622460915712/
- Share URL: https://www.linkedin.com/posts/hirokitamba_aisafety-llmevaluation-preregistration-activity-7477626622460915712-VDq2
- SHA-256 (at commit `ad33083`): `04b6bf1a03c1183a0a892220ecdac0a5b95d258ed4396577feea5dacc24b203c`

Note: this section is appended *after* the LinkedIn post (the SHA-256 of the
current file will no longer match `04b6bf1a...` once this section is included).
The verification procedure for a third-party reviewer is:

```
git checkout ad33083 -- benchmarks/preregistration.md
sha256sum benchmarks/preregistration.md   # expect: 04b6bf1a03c1183a0a892220ecdac0a5b95d258ed4396577feea5dacc24b203c

# Confirm matrix.json at that commit contained only OpenAI+Anthropic results:
git show ad33083:benchmarks/full_results/matrix.json | \
  python -c "import json,sys; m=json.load(sys.stdin); print({v: list(s.keys()) for v,s in m.items()})"
# expect: only openai/gpt-4o-mini and anthropic/claude-haiku-4-5 with 5 subjects each
```

The LinkedIn post timestamp + this verification procedure form the closed-loop
anchor: the file hash was published *before* observation of the Google/Grok
cells, and the commit history establishes that the matrix.json at hash time
contained no data for the cells being predicted.
