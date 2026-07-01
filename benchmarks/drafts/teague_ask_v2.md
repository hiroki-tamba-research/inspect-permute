# Teague ask v2 — flagship access for v1.0 validation

**Status**: send-ready (updated after arXiv draft work, before 14:00 JST send window).
**Recipient**: Charles Teague (Meridian Labs / UK AISI inspect\_ai)
**Context**: follows #4304 invitation (2026-06-30); user has not yet posted "I'll take this on"
**Recommended channel**: email (preferred) or LinkedIn DM. #4304 comment for separate commitment post.
**Recommended timing**: send during Boston AM = JST 14:00–18:00.

---

## Subject

`inspect_permute v0.1 done + flagship-access question`

## Body

Hi Charles,

I'm about to post the "I'll take this on" reply to #4304. Before I do, wanted to share what came out of the v0.1 validation. It shapes the maintenance scope.

I ran the extension across 4 vendors × 5 MMLU subjects × 50 Q × 24 permutations: 24,000 calls under temperature=0, bootstrap CI on V, falsifier predictions pre-registered via a LinkedIn-timestamped SHA-256 hash before the second half of the data was observed.

- **gpt-4o-mini**: bias active on 4/5 subjects. formal_logic shows V=0.18, A→D accuracy 73→50%. Clean monotone processing_load signature.
- **claude-haiku-4-5**: active on 2/5 subjects (elementary, philosophy), non-monotone D-drop pattern, classified content_ambiguity.
- **gemini-2.5-flash, grok-3**: no detectable bias on any subject. But MMLU saturates them at 95–99% accuracy, so the right reading is "no signal," not "no bias."

The structural finding: position bias is detectable only in a ~60–95% base-accuracy "Goldilocks zone." Standard MMLU puts every flagship-tier model above it, so the extension currently answers "does this benchmark expose bias on this model" but not yet "does this model have bias."

For v1.0 I'd like to validate against frontier-tier models on benchmarks that bring them into the zone — GPT-5, Claude Opus 4.8, Gemini 3 Pro, Grok 4, and pre-release variants where it applies. I have personal cheap-tier access; flagship access through AISI's existing vendor agreements would close the empirical gap. If there's a path I can plug into, I'd be glad to. If not, I'll frame v1.0 around the diagnostic use case — a `diagnose_band` API that lets users skip 30-minute Gemini sweeps that turn out to be inactive (a pain point I hit live during this run).

The arXiv writeup was submitted this morning (currently in moderation as submit/7771934; final arXiv ID will land tomorrow). Happy to share matrix.json, the figures, the preregistration commit hash, or the paper itself if any of that would be useful for design review on your end.

Best,
Hiroki

---

## Changes from v1

- Updated arXiv progress claim from "draft starts today" to concrete word count and timeline (signals work in flight, not vague intent).
- Added "pre-release variants where it applies" to the model list — slight broadening that opens room for Mythos / GPT-5-internal etc. without naming them explicitly.
- Mentioned section drafts as a shareable artifact, alongside matrix.json and figures, in case Teague wants methodology-level review rather than just summary stats.
- Tightened a couple of sentences (em-dash → period) per the same voice pass used on the paper itself.
- No change to the soft-fallback structure (`diagnose_band`) or the absence of the Fable precedent.

## Pre-send checklist

- [ ] Channel decided (email preferred; LinkedIn DM acceptable; GitHub email if visible from #4304 thread)
- [ ] Sent during JST 14:00–18:00 window
- [ ] "I'll take this on" reply to #4304 posted separately, same day
- [ ] Channel + timestamp recorded for memory update
- [ ] Attachment plan: if email, paste matrix.txt summary inline + offer files on request rather than attaching unsolicited PDFs

## Variations (if asked to soften / harden — unchanged from v1)

**Softer**: drop the `diagnose_band` paragraph, end at "closes the empirical gap."

**Harder (reserve)**: add Fable precedent line only if a first ask is declined:
> "I should note I was abruptly cut off from Fable 5 access mid-research on 2026-06-12 — exactly the structural gap inspect_permute is built to surface. Independent validation of frontier models depends on tooling authors retaining access to the targets."
