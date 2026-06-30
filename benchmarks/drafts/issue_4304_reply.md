# inspect_ai/#4304 — "I'll take this on" public reply

**Channel**: GitHub comment on https://github.com/UKGovernmentBEIS/inspect_ai/issues/4304
**Tone**: brief, professional, commitment + transparency about current state
**Post timing**: any time (GitHub doesn't sleep); ideally same day as the Teague private ask so the public commitment is contextualized by what Teague already knows

---

## Reply text

Thanks @cteague — I'll take this on.

I have a v0.1 implementation already running (deterministic per-epoch permutation, `position_bias_score` scorer, χ² + Cramér's V report with bootstrap CI) and just finished an empirical validation pass across 4 vendors × 5 MMLU subjects × 50 Q × 24 perms. Surfaced a structural finding: position bias is detectable only in a narrow base-accuracy band (~60–95%), so on standard MMLU subjects the tool can't yet measure flagship-tier models (they sit above the band). I'll be writing up the methodology + 3-band findings as an arXiv preprint before publishing the package, and then upstreaming it as a properly maintained extension following the inspect_ai conventions.

I'll keep this issue updated as I move toward v1.0. Happy to share the preregistration + matrix outputs if that's useful for design review.

---

## Notes

- Doesn't disclose the figures or specific vendor V values (saves them for paper)
- "v0.1 already running" = signals "I'm serious, not just claiming"
- "arXiv preprint before publishing the package" = explains the timing of the public PR (deferred for priority)
- "happy to share" = open door without forcing
- "upstreaming following the inspect_ai conventions" = signals respect for maintainer culture
- @cteague handle — VERIFY before posting; check the actual #4304 thread for his GH handle

## Sequencing recommendation

1. Send Teague private ask (email/LinkedIn) — wait for any response window (24-48h)
2. Post this #4304 reply regardless of his response (commitment shouldn't be hostage to flagship access)
3. Start arXiv draft in parallel

If Teague responds positively to flagship access, mention it in the #4304 reply afterthought or in a follow-up comment. If not, the public reply still works as-is.
