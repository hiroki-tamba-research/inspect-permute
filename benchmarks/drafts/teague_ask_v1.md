# Teague ask — flagship access for v1.0 validation

**Status**: polish-ready draft, awaiting send decision (channel + timing).
**Recipient**: Charles Teague (Meridian Labs / UK AISI inspect_ai)
**Context**: follows #4304 invitation (2026-06-30); user has not yet posted "I'll take this on"
**Recommended channel**: email or LinkedIn DM (private). #4304 comment for separate commitment post.
**Recommended timing**: send during Boston business hours (early/mid afternoon JST = early/mid morning Boston EDT)

---

## Subject

`inspect_permute v0.1 done + flagship-access question`

## Body

Hi Charles,

I'm about to post the "I'll take this on" reply to #4304. Before I do, wanted to share what came out of the v0.1 validation — it shapes the maintenance scope.

I ran the extension across 4 vendors × 5 MMLU subjects × 50 Q × 24 permutations (24,000 calls, temperature=0, bootstrap CI on V, pre-registered via LinkedIn-timestamped SHA-256 before observation):

- **gpt-4o-mini**: bias active on 4/5 subjects. formal_logic gives V=0.18, A→D accuracy 73→50% (clean monotone processing_load).
- **claude-haiku-4-5**: active on 2/5 subjects, non-monotone D-drop pattern (content_ambiguity).
- **gemini-2.5-flash and grok-3**: no detectable bias on any subject — but MMLU saturates them at 95-99% accuracy, so this is "no signal," not "no bias."

The structural finding: position bias is detectable only in a ~60–95% accuracy "Goldilocks zone." Standard MMLU puts flagship models above it, so the extension currently answers "does this benchmark expose bias" but not yet "does this model have bias."

For v1.0 I'd like to validate against frontier-tier models on benchmarks that bring them into the zone (GPT-5, Claude Opus 4.8, Gemini 3 Pro, Grok 4). I have personal cheap-tier access; if there's a path through AISI's existing vendor agreements I could plug into, that closes the empirical gap. If not, I'll frame v1.0 around the diagnostic use case instead — a `diagnose_band` API that tells users which tier their benchmark probes, so a 30-minute Gemini sweep doesn't turn out to be inactive (a pain point I hit live during this run).

Happy to share matrix.json, 4 figures, and the preregistration commit hash. arXiv draft starts today.

Best,
Hiroki

---

## Notes on the framing

- Opens with respect for his time ("before I post on #4304") + commitment signal (you're going to post)
- 3 vendor bullets carry the empirical weight; flagship audience can parse immediately
- "Goldilocks zone" is the original concept; introducing it as terminology stakes a claim
- Specific ask names specific models — easier for him to know what to advocate for inside AISI's vendor channel
- Soft fallback ("if not, diagnose_band") demonstrates the project survives a "no" — reduces pressure on him
- Attachments offer (matrix.json, figures, commit hash) signals reproducibility-first culture without forcing it
- No mention of: Fable precedent (grievance), Hollywood angle (off-topic), NMI/arXiv strategy (not his concern)

## Pre-send checklist

- [ ] Send during Boston AM (= JST afternoon ~14:00-18:00) so it sits at top of his inbox
- [ ] Decide channel: email (preferred), LinkedIn DM, or GitHub if you have his GH email visible
- [ ] Separately post the "I'll take this on" reply to #4304 (short, public)
- [ ] If a tracking link exists from #4304 thread, attach figures via Google Drive or direct file send
- [ ] Save the sent timestamp + channel for memory update

## Variations (if asked to soften / harden)

**Softer version**: drop the `diagnose_band` paragraph entirely, end at "closes the empirical gap." Less commitment to a specific v1.0 shape.

**Harder version**: add at the end:
> "I should note I was abruptly cut off from Fable 5 access mid-research on 2026-06-12 — exactly the structural gap inspect_permute is built to surface. Independent validation of frontier models depends on tooling authors retaining access to the targets."
Use only if a first ask is declined. Holds the precedent in reserve.
