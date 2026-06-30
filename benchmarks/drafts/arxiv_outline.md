# arXiv paper outline — inspect_permute / Position-bias permutation diagnostic

**Working title candidates**:
1. *Position Bias is Hidden Behind Ceiling Effects: A Permutation Diagnostic for LLM Benchmarks*
2. *The Goldilocks Zone of Position-Bias Detection: A Two-Mechanism Framework*
3. *When Strong Models Hide Their Biases: Capability-Gated Detection of Position Effects in LLM Evaluations*

**Preferred**: #1 (matches the empirical finding directly + clean continuation of arXiv 2606.26185 "Necessary but Not Sufficient" framing).

**Authors**: Hiroki Tamba (sole author, independent researcher)

**Length target**: 8-12 pages main + appendix (preregistration verification, full bootstrap tables, additional figures)

**Submission category**: cs.AI primary, cs.LG cross-list. Endorsement: Luca Nannini (per `arxiv_csai_endorsement_luca.md`).

---

## Abstract (~200 words)

Position bias in multiple-choice LLM evaluation is a known confound, but published measurements have used single shuffle protocols that don't separate the bias signal from sampling noise. We introduce `inspect_permute`, an extension to the UK AISI inspect_ai evaluation framework that runs exhaustive answer-order permutations per question and reports the chi-squared / Cramér's V signature of position bias with bootstrap CI. Using the tool across 4 vendors × 5 MMLU subjects × 50 questions × 24 permutations (24,000 API calls, temperature=0, pre-registered before observation), we find that **position bias is statistically detectable only within a ~60–95% base-accuracy "Goldilocks zone."** Below the zone, processing-load swamps the signal; above it, ceiling effects eliminate variance. Within the zone we observe two distinct shape signatures — monotone A→D decrease (processing_load) and non-monotone D-drop (content_ambiguity) — that map to a capability-gradient model: low-tier models show processing_load dominance, mid-tier models show content_ambiguity emergence on subject-intrinsic noise, high-tier models show neither because the measurement instrument saturates. This complements arXiv 2606.26185 ("Necessary but Not Sufficient"): the prior paper reported the ceiling-effect side of the detection window, this paper closes the floor side and characterises the window. Implications for AI safety evaluation include a pre-sweep `diagnose_band` API and a vendor-rebuttal flowchart.

**Key claims for abstract** (in order of importance for skim reading):
1. Tool exists and is reproducible (open source, MIT, inspect_ai extension)
2. 24,000-call empirical study, pre-registered
3. Goldilocks zone finding (novel)
4. Two mechanism shape signatures
5. Continuation of 2606.26185

---

## §1 Introduction (~1.5 pages)

### 1.1 The position bias problem
- MCQ benchmarks (MMLU, BBH, AGIEval) dominate LLM capability claims
- Known phenomenon: models pick "A" more than chance even after controlling for content
- Existing literature: single-shuffle measurements or qualitative observations
- Open question: *which models, on which benchmarks, under what conditions, with what magnitude*

### 1.2 The measurement problem
- Existing protocols can't separate: real bias signal × sampling noise × ceiling saturation × floor processing-load
- We need an instrument with built-in null calibration

### 1.3 Contribution preview (3 bullet points)
- Tool: `inspect_permute` — exhaustive permutation testing with χ² + Cramér's V + bootstrap CI, drop-in extension to inspect_ai
- Empirical: 4 vendors × 5 subjects, pre-registered, reveals Goldilocks zone structure
- Theoretical: two-mechanism framework + capability-tier model, closes the floor side of the detection window opened by 2606.26185

### 1.4 Relation to prior work
- arXiv 2606.26185 ("Necessary but Not Sufficient") — temperature-side methodological foundation, also identified ceiling effect for high-tier models
- Standard MCQ bias literature (Zheng et al., others) — single-shuffle protocols
- Inspect AI ecosystem (Allaire, Teague, UK AISI) — extension framework this builds on
- IRT (Lord 1952, Birnbaum 1968) — item discriminability concept (parallel phenomenon, independent mechanism)

---

## §2 Permutation diagnostic — design philosophy (~1.5 pages)

### 2.1 Why permutations
- Single shuffle = one sample from k! orderings; cannot tell signal from noise
- Exhaustive permutation = each question evaluated under all k! orderings → null distribution known
- For k=4 (standard MCQ): 24 permutations per question, computationally tractable

### 2.2 Epoch-as-permutation-slot architecture
- inspect_ai's existing `epochs` parameter = natural fit for permutation runs
- Deterministic mapping: (sample_id, epoch) → permutation index
- Why determinism matters: reproducibility, pre-registration verifiability

### 2.3 The chi-squared formulation
- H₀: accuracy is independent of which presented position holds the correct answer
- Contingency table: k presented positions × {correct, incorrect}
- Test statistic: Pearson χ² (no Yates correction for k≥3)
- Effect size: Cramér's V = √(χ²/(N·(min(r,c)−1)))
- Why V and not just p: sample size independence; comparable across vendor cost tiers

### 2.4 Shape diagnostics — distinguishing two mechanisms
- Spearman ρ between presented position and accuracy
- ρ ≤ -0.5 → monotone decrease (processing_load)
- ρ near 0 with V detected → non-monotone (content_ambiguity)
- Why ρ as descriptive classifier rather than inferential test: n=4 positions too few for significance on ρ alone

### 2.5 Connection to IRT
- Item Response Theory's "item discriminability" describes parallel phenomenon in human testing
- Mechanism is independent: LLM bias arises from token-level position cues in attention; human bias arises from latent-trait estimation noise
- We borrow the conceptual frame, not the formal model

---

## §3 Implementation (~1 page)

### 3.1 Package overview
- `permute_choices`: solver, deterministic per-epoch permutation
- `position_bias_score`: scorer, records position metadata + computes correctness
- `generate_bias_report`: chi-squared + Cramér's V + per-position accuracy
- `shape_diagnostics`: Spearman ρ + bootstrap CI + mechanism classifier
- `diagnose_band` (v0.2 design): scout-based pre-sweep band predictor

### 3.2 Reproducibility infrastructure
- temperature=0 where supported; retry_on_error=2 for transient failures
- Bootstrap n=1000 for V and ρ CIs
- Log all eval traces; matrix.json artifact per cell
- Pre-registration protocol: SHA-256 of falsifier predictions posted to LinkedIn before data observation; git tags timestamp the file

### 3.3 The classifier and a discovered flaw
- v0.1 classifier (preregistered): (V ≥ 0.05 floor, ρ ≤ -0.5) → processing_load; (V ≥ 0.05, ρ > -0.5) → content_ambiguity
- During the sweep: Grok × elementary returned V=0.058 with p=0.26 — formally content_ambiguity but clearly noise
- Refined classifier (v0.2, post-hoc): adds p-value gating — `if p ≥ α OR V < V_floor → inactive`
- Pre-registered numbers preserved; refinement disclosed as Section 5 contribution

---

## §4 Empirical results (~3 pages)

### 4.1 Sweep design
- 4 vendors: gpt-4o-mini (OpenAI), claude-haiku-4-5 (Anthropic), gemini-2.5-flash (Google), grok-3 (xAI)
- 5 MMLU subjects (easy → hard): elementary_mathematics, college_mathematics, formal_logic, professional_medicine, philosophy
- 50 questions per subject, 24 exhaustive permutations, temperature=0
- Total: 24,000 API calls
- Pre-registration: timestamp 2026-06-30, LinkedIn SHA-256 anchor

### 4.2 Headline matrix
**Figure 1: vendor × subject heatmap of Cramér's V with mechanism overlay** (V values, red outlines = processing_load, blue outlines = content_ambiguity, no outline = inactive).

Quick reading:
- gpt-4o-mini: bias active 4/5 (all except college_math), V 0.08–0.18
- haiku-4-5: bias active 2/5 (elementary, philosophy), V 0.09–0.10
- gemini-2.5-flash: 0/5, all V ≤ 0.05
- grok-3: 0/5, all V ≤ 0.06

### 4.3 Mechanism signatures
**Figure 2: 20-panel small multiples of accuracy by presented position.**
- gpt-4o-mini cells where active: monotone A → D decrease (formal_logic 73 → 50)
- haiku cells where active: non-monotone, D position drops while A/B/C remain near ceiling

### 4.4 V × ρ classification
**Figure 3: scatter of effect size against Spearman ρ, with quadrant boundaries.**
- Bottom-right (high V, strong negative ρ): processing_load cluster (all gpt-4o-mini)
- Mid-right (moderate V, ρ near -0.4): content_ambiguity cluster (haiku elementary, haiku philosophy)
- Left (V < 0.05): inactive cluster (all Gemini, all Grok except elementary borderline)

### 4.5 Goldilocks zone — capability gradient
**Figure 4: base accuracy × Cramér's V scatter, with the 60-95% accuracy band shaded.**
- All high-V cells (active processing_load + content_ambiguity) sit within the band
- Above 95%: all cells below V floor — high-tier saturation
- Below 60%: not sampled here (no model is that bad on these subjects) but predicted by floor argument
- The band is narrower than expected: even haiku × elementary (acc 99%) and haiku × philosophy (acc 94%) borderline-detect content_ambiguity, suggesting the upper edge of the zone depends on subject's intrinsic decision noise

### 4.6 Pre-registered falsifier verification
Three pre-registered falsifiers (LinkedIn-anchored SHA-256 verifiable):

| Falsifier | Prediction | Verdict |
|---|---|---|
| 1. college_math null | V<0.10 AND p>0.05 for all 4 vendors | CONFIRMED (4/4) |
| 2. philosophy non-monotone for flagships | If bias detected, ρ > −0.5 in ≥2 flagships | INCONCLUSIVE (no bias detected, framework silent) |
| 3. flagship ceiling on elementary | V<0.10 for gemini and grok | CONFIRMED (V=0.05, 0.06) |

Per-cell prediction hit rate (10 unobserved cells): V range 6/10, class 5/10. **All misses systematic** — predicted content_ambiguity active in flagships, observed inactive. Same direction = capability threshold underestimated, *a posteriori* explained by Goldilocks zone refinement. Reported here as honest empirical correction, not framework rejection.

### 4.7 Robustness check — Anthropic retry under credit exhaustion
During the first run Anthropic API credit ran out mid-sweep. retry_on_error=2 preserved all 1200 runs per cell. A clean re-run after topup showed max ΔV = +0.0058 across all 5 anthropic cells; philosophy V identical to 4 decimal places. Documents the tool's measurement integrity under provider-side disruption.

### 4.8 Cost asymmetry observation (exploratory, not pre-registered)
Same protocol, vendor-by-vendor wall-clock and token cost:

| vendor | avg min/cell | thinking-token fraction |
|---|---|---|
| openai/gpt-4o-mini | 2.0 | 0% |
| anthropic/claude-haiku-4-5 (clean) | 4.3 | 0% |
| google/gemini-2.5-flash | 15 (5–37 range) | 85% |
| grok/grok-3 | 5 (varies) | 50%+ |

Implication: same eval protocol carries 7.5× wall-clock cost on Gemini vs OpenAI (peak 18.5× on college_math). Resource-rich labs only can replicate full sweeps on reasoning-trace vendors. Eval ecosystem inherits the cost asymmetry of the underlying inference platforms.

---

## §5 Implications (~1.5 pages)

### 5.1 Two-mechanism + three-band framework as benchmark calibration
- Practical use: extension authors and benchmark designers can ask "does my benchmark probe model X within the Goldilocks zone?"
- `diagnose_band` API design: 1-min scout (2 orthogonal permutations × 25 questions) returns band classification + skip_full_sweep recommendation
- Saves 30+ min Gemini-style sweeps that turn out inactive (pain point experienced live during this work)

### 5.2 Vendor-rebuttal diagnostic flowchart
When a vendor claims "our model is not position-biased":
- Step 1: check published benchmark accuracy. If >95%, classify as `not measurable on this benchmark` (ceiling)
- Step 2: if 70-90%, run permutation test. Detected V > 0.05 → quantify mechanism
- Step 3: if <60%, processing_load dominant — content_ambiguity not separable
This is the rebuttal users can deploy against vendor benchmark marketing.

### 5.3 Methodological honesty as primary value
- All systematic prediction misses pointed the same way
- Classifier flaw discovered mid-sweep, refinement disclosed
- v1 vs clean v2 replication included as robustness evidence
- These are not embarrassments; they are the kind of self-correction that distinguishes a measurement instrument from a marketing claim

### 5.4 Pre-registration via SHA-256 LinkedIn anchor — a portable protocol
- No paywalled venue needed for timestamp
- Single public post + git commit hash + LinkedIn post URL = verifiable chain
- Replicable by any independent researcher without institutional infrastructure
- Documents a new lightweight pre-registration norm appropriate for fast-moving AI eval work

### 5.5 Open questions
- Does the Goldilocks zone width depend on the choice of k (number of options)? Pilot suggests yes for k=5 (philosophy) but more data needed
- Is processing_load → content_ambiguity transition smooth or discrete? n=2 within haiku suggests discrete but tiny n
- Do reasoning-trace models (Gemini 2.5, Grok 3 with thinking) genuinely lack bias, or is the thinking pass laundering it before output?

### 5.6 Connection to arXiv 2606.26185 (closing)
- Prior paper: ceiling effect (high band) — bias is necessary but not sufficient for capability deficit
- This paper: floor effect (low band) + Goldilocks zone — capability deficit is needed for bias to be visible
- Two-paper arc: brackets the detectable region in capability space; refines what bias measurements can and cannot tell us

---

## §6 Conclusion (~0.5 pages)

- Tool: open-source, MIT, inspect_ai extension. Available at GitHub (URL placeholder).
- Empirical: position bias in current frontier models is hidden behind ceiling, not measured-and-absent
- Theoretical: detection requires a Goldilocks zone; the zone is narrower than commonly assumed
- Operational: the extension package + diagnostic flowchart let evaluation designers ask sharper questions
- Future: v1.0 to validate against flagship-tier models (GPT-5, Opus 4.8, Gemini 3 Pro, Grok 4) on benchmarks engineered to bring them into the zone; requires UK AISI / NIST collaboration for pre-deployment access

---

## Appendices

### A. Preregistration verification procedure
- Step-by-step git checkout of commit `ad33083`
- SHA-256 recomputation matching the LinkedIn-posted `04b6bf1a...`
- matrix.json at commit time = 10/20 cells (OpenAI + Anthropic only)
- Independent reviewer can verify in 3 commands

### B. Per-cell raw data table (all 20 cells)
- V, V CI, p, ρ, ρ CI, accuracy by position, picked-when-wrong distribution
- Total: ~20 rows × 12 cols

### C. Bootstrap CI computation
- 1000 resamples of (sample_id, epoch) rows with replacement
- 2.5th and 97.5th percentile of V and ρ
- Code in `inspect_permute/shape_diagnostics.py`

### D. Falsifier 1 detail — college_math null
- All 4 vendor V values + p-values + ρ values
- The null prediction's robustness across capability tiers

### E. Wall-clock + token cost table
- Per-cell breakdown across vendors
- Cost asymmetry quantification

### F. Methodological note — scout contamination fix in v0.2 `diagnose_band`
- Single-permutation scout vulnerable to the bias being diagnosed
- Two-permutation orthogonal scout (identity + reverse) cancels position effects at same call budget
- Discovered through dogfooding during this work

---

## Reference list draft

1. Tamba H. (2026). *Necessary but Not Sufficient: Temperature Control in LLM Position Bias Measurement*. arXiv:2606.26185. (METHODOLOGICAL ANCESTOR)
2. Allaire JJ, Teague C, et al. (2025). *Inspect AI: A framework for large language model evaluations*. UKGovernmentBEIS/inspect_ai.
3. Lord FM. (1952). *A theory of test scores*. Psychometric Monograph 7. (IRT precedent)
4. Birnbaum A. (1968). *Some Latent Trait Models and Their Use in Inferring an Examinee's Ability*. (IRT precedent)
5. Zheng L et al. (2024). *Large language models are not robust multiple choice selectors*. ICLR. (PRIOR ART)
6. Wang B et al. (2024). *Beyond the Answer: Position Bias in Multiple-Choice LLM Evaluation*. (PRIOR ART)
7. Pezeshkpour P, Hruschka E. (2024). *Large Language Models Sensitivity to the Order of Options in Multiple-Choice Questions*. (PRIOR ART)
8. Hendrycks D et al. (2021). *Measuring massive multitask language understanding (MMLU)*. (DATASET)
9. Sismondo S. (2018). *Ghost-Managed Medicine*. (CROSS-DOMAIN PARALLEL — institutional capture of expert knowledge)
10. Tamba H. (2026, in review). *Ghost-Managed Governance*. Social Studies of Science. (SAME-AUTHOR CROSS-REFERENCE)

---

## Drafting priority order

1. **§4 (Results)** — already have all the data, plus 4 figures. Write this first; it's the spine.
2. **§3 (Implementation)** — short, descriptive, can lift directly from README + code docstrings.
3. **§2 (Design)** — needs careful prose for the epoch-as-slot architecture and shape diagnostics rationale.
4. **§5 (Implications)** — high-leverage section; takes most polish.
5. **§1 (Intro)** — write last; needs to reflect what §2-5 actually say.
6. **Abstract** — write after §1.
7. **Appendices** — fill from sweep artifacts; mostly mechanical.

Estimated drafting time: 1-2 weeks for v1 submission-ready. Faster if §4 is preserved as-is and §5 is allowed to evolve over reviewer cycle.

## Submission strategy

- arXiv cs.AI primary, cs.LG cross-list, endorsed by Luca Nannini
- Submission date: TBD, but aim for ~2 weeks from sweep completion (2026-07-14 target)
- Sequence: arXiv submit → DOI → simultaneous public push of inspect_permute repo + #4304 draft PR
- After arXiv reception: NMI Correspondence draft using the 4-layer evidence chain + this sweep matrix
