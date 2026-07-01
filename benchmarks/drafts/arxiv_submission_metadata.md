# arXiv submission metadata — copy/paste ready

**Submission package**: `C:\LLMDB\inspect_permute\arxiv_submission.zip` (380 KB)

Contents: `main.tex`, `bibliography.bib`, `sections/*.tex` (9 files), `figures/*.png` (4 files)

Submission URL: <https://arxiv.org/submit>

---

## Title

```
Position Bias is Hidden Behind Ceiling Effects: A Permutation Diagnostic for LLM Benchmarks
```

## Authors

```
Hiroki Tamba
```

Affiliation field:
```
Independent researcher
```

## Abstract (plain text — paste into arXiv form)

```
Position bias in multiple-choice LLM evaluation is widely cited as a confound in capability comparisons, but published measurements rely on single answer-order shuffles whose results confound the bias signal with content-level noise and sampling stochasticity. I introduce inspect_permute, an open-source extension to the inspect_ai evaluation framework that runs exhaustive answer-order permutations per question and reports the chi-squared / Cramer's V signature of position bias with bootstrap confidence intervals. I apply the tool across four vendors and five MMLU subjects -- gpt-4o-mini, claude-haiku-4-5, gemini-2.5-flash, grok-3, on elementary_mathematics, college_mathematics, formal_logic, professional_medicine, and philosophy -- for a total of 24,000 API calls under temperature-0 generation, with falsifier predictions pre-registered via a SHA-256 hash posted publicly before half the data was observed. Position bias turns out to be statistically detectable only within a roughly 60-95% base-accuracy Goldilocks zone. Below the zone, processing-load dominance swamps subject-specific signal. Above it, ceiling effects compress the variance below the chi-squared test's resolution. Within the zone, the detectable cells separate into two mechanism types with distinct shape signatures: monotone A->D decrease (processing_load, observed in low-tier models across subjects) and non-monotone D-drop (content_ambiguity, observed only in subject-intrinsic noisy domains and only in a narrow capability band). Standard MMLU subjects place every frontier-tier model in the sweep above the detection band, so the absence of bias signal in those cells should be read as "not measurable on this instrument," not "model is unbiased." Together with the ceiling-effect characterisation reported in arXiv 2606.26185, the present work brackets the detectable region of position-bias measurement from above and below, and makes the central question of the field -- whether frontier models actually carry position bias when measured by an instrument calibrated to their capability level -- askable in a verifiable form. The package and the matrix data are open under MIT, with the preregistration verifiable from a public hash anchor.
```

## Categories

- **Primary**: `cs.AI` (Artificial Intelligence)
- **Cross-list**: `cs.LG` (Machine Learning) — optional but recommended for visibility

## Comments field

```
25 pages, 4 figures, 2 appendices. Code, data, and preregistration verification at https://github.com/TambaClan/inspect_permute. Companion paper: arXiv:2606.26185.
```

## License

CC BY-NC-ND 4.0 (per author's standing policy — matches previous deposits).

If arXiv's license dropdown does not include CC BY-NC-ND, fall back to:
- `arXiv.org perpetual, non-exclusive license to distribute this article` (the default)

The CC license is then specified separately in the GitHub repo + via the preregistration document.

## Pre-submit verification checklist

- [ ] Confirm cs.AI endorsement is still active (auto-confirm if 2606.26185 was cs.AI)
- [ ] Confirm author info (no co-authors, ORCID linkage if available)
- [ ] Verify abstract has no Unicode that arXiv flags (em-dash → `--`, smart quotes → straight)
- [ ] Upload `arxiv_submission.zip`
- [ ] Wait for arXiv's autocompile to produce its own PDF
- [ ] Compare arXiv PDF page count to local (should match ~25 pages)
- [ ] Submit for moderation

## Expected timeline (Boston EDT reference)

- Submit: 2026-07-01, ~10:00 JST = ~21:00 EDT (Tuesday evening)
- arXiv moderates overnight
- Public posting: 2026-07-02 ~20:00 UTC = morning of 2026-07-03 JST

## Post-submission actions (after arXiv ID is assigned)

1. Record arXiv ID in `C:\LLMDB\inspect_permute\benchmarks\drafts\` and update memory.
2. Update Teague ask draft with the arXiv ID: replace "arXiv draft in active development" with the specific identifier.
3. Update `inspect_permute` repo README with arXiv citation.
4. Post #4304 "I'll take this on" reply with the arXiv ID.
5. Tag the local git repo: `arxiv-submitted-2026-07-01` pointing at the submission commit.
