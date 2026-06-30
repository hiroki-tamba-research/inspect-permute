# §5 Implications

## 5.1 Calibrating a benchmark to a model tier

The most actionable consequence of the Goldilocks zone observation is that an evaluation designer cannot answer "does model $M$ have position bias on benchmark $B$" without first asking "is $M$'s base accuracy on $B$ inside the detection window." The matrix in §4 makes the point concretely. gemini-2.5-flash and grok-3 sit above 0.95 on every MMLU subject I ran, and at that accuracy level no permutation diagnostic can produce a verdict beyond "not measurable on this instrument." Reading the absence of a chi-squared signal as evidence the model is unbiased is a category error.

The remedy is a calibration step before the full sweep. I propose `diagnose_band`, a short scout protocol that estimates a model's base accuracy on a benchmark using a small number of API calls and classifies the resulting cell into one of three bands. High (accuracy $\geq$ 0.95, ceiling-saturated, full sweep skipped). Middle (0.60–0.95, full sweep recommended, results interpretable). Low (below 0.60, processing-load dominant, content-ambiguity signal not separable). The scout uses two orthogonal permutations applied to 25 questions: the identity permutation and the reverse. Any first-order position effect cancels across the pair, so the accuracy estimate is not contaminated by the very bias the full sweep is supposed to detect. The two-permutation scout costs 50 calls, about 1\% of a full sweep at standard $k=4$.

The scout produces a recommendation rather than a measurement. A high-band classification turns the immediate research question — does this model have position bias on this benchmark — into a different question: which benchmark would put this model inside the zone. The diagnostic does not answer that question by itself, but it lets the designer stop spending 30-minute Gemini calls on cells that will return no usable signal. The cost asymmetry result of §4.8 makes the saving practically important. A single high-band cell that runs to completion on a thinking-trace vendor can consume more wall-clock than five low-band cells on a non-reasoning vendor.

## 5.2 A flowchart for reading vendor bias claims

The matrix structure also gives evaluators a sharper way to read vendor marketing. A claim of the form "our model has accuracy $X$ and no position bias on benchmark $B$" should be parsed as three questions, in order.

First, is the model's accuracy at $X$ above 0.95? If so, the no-bias claim is unverifiable on $B$. The vendor has measured saturation, not bias.

Second, if the accuracy sits in the 0.60–0.95 band, was the bias measurement done with permutation enumeration or with a single shuffle? A single-shuffle no-bias claim is at best a non-significance from one draw of $k!$ orderings, not a verified null.

Third, if the measurement was done correctly and the accuracy is inside the band, what was the effect size and the shape? Cramér's V near 0.05 with $\rho$ near 0 is consistent with the null. Cramér's V near 0.05 with $\rho$ near $-1.0$ is suggestive of weak processing-load and should not be dismissed.

This is not a flowchart that demolishes vendor claims. Many will pass it. It is a flowchart that separates verifiable claims from unverifiable ones, and the second category is more common than the first under current measurement practice.

## 5.3 The cost asymmetry is an eval-ecosystem problem

§4.8 reported that the same protocol costs 7.5$\times$ more wall-clock on gemini-2.5-flash than on gpt-4o-mini on average, with a peak of 18.5$\times$ on the same college\_math cell. The cost is not paid by the vendor. It is paid by anyone who wants to evaluate the vendor. An independent researcher running a four-vendor sweep on a single workstation will find the gemini cells alone consuming most of the run time.

This matters for the ecology of LLM evaluation. Pre-deployment safety evaluation, as currently practised, is performed primarily by the model vendors themselves and by national AI safety institutes with privileged access to internal model variants. The set of independent third parties able to replicate or contest these evaluations is constrained by what they can afford in compute time. As models shift toward extended reasoning traces, the asymmetry compounds. Each replication step becomes more expensive without the underlying methodology becoming any harder. The result is an evaluation ecosystem in which the vendors set the cost basis for the very tests they are being evaluated against.

I do not propose a remedy here. The point is that the cost asymmetry is not a side observation of the present sweep. It is a structural feature of the eval landscape that any future bias-detection tooling will inherit, and the permutation diagnostic is one of the cheaper such tools per result.

## 5.4 Preregistration without a registered-report venue

The pre-registration protocol I used here — local git commit with file-level SHA-256, public hash post to a dated platform, an on-disk data snapshot at hash time — is portable. It needs no relationship with a registered-report journal, no editorial review of the prediction, no platform fee. The git tag is the file-state anchor. The public hash post is the timestamp anchor. The matrix snapshot at that commit is the observation-state anchor. Any reader can verify the three in sequence using `git checkout`, `sha256sum`, and a JSON read of the matrix file. The verification procedure is reproduced in Appendix A and takes under a minute on a modern laptop.

I used LinkedIn for the public hash post because I already had an active account with timestamped posts, but the protocol does not depend on the platform. Any service that produces a public, timestamped, non-revisable artifact would serve. The point is that pre-registration is a habit of disclosure, not a feature of a venue. The cost of the protocol is the discipline to commit predictions before observation, which is the actual scarce resource.

The protocol also accommodates partial pre-registration. In the present work, the falsifier rules and the per-cell expected ranges were committed before observation, but the mechanism classifier itself was refined post-hoc (§3.3). The git history records which classifier version was used to score which prediction, so the methodological boundary between pre-registered and exploratory work is visible in the commit log. No reader has to take the author's word for the boundary. The verification procedure surfaces it directly.

## 5.5 What we did not measure

A first limitation worth naming directly. The sweep used five MMLU subjects, a single benchmark family. Whether the Goldilocks zone width and the band thresholds I observe transfer to non-MMLU benchmarks (BBH, AGIEval, FrontierMath, TruthfulQA) is an empirical question, not an answered one. Standard MMLU is saturated for current frontier-tier models on most subjects, which is precisely the condition that produces the high-band ceiling I report. Benchmarks with denser hard items would put more cells inside the zone and yield more independent observations of the two mechanisms. The framework as stated should be tested on at least one non-MMLU corpus before any general claim about benchmark calibration is taken to apply.

Beyond benchmark scope, three open questions are exposed by the present sweep and left for future work.

The upper edge of the Goldilocks zone is subject-dependent. haiku × elementary at accuracy 0.99 and haiku × philosophy at accuracy 0.94 both register content-ambiguity bias, suggesting the edge depends on intrinsic decision noise in the subject domain rather than on a fixed accuracy threshold. Characterising this dependence requires a denser sampling of (subject, accuracy) combinations than five MMLU subjects can support.

The floor edge of the zone is predicted by extrapolation but not directly observed. The lowest base accuracy in the sweep is 0.61 (gpt-4o-mini on formal\_logic). A model-benchmark combination below 0.60 should, on the framework, show neither processing\_load nor content\_ambiguity in a separable form, but I have no empirical point that anchors the prediction.

The reasoning-trace vendors (gemini-2.5-flash, grok-3) showed no detectable bias on any subject in the sweep. Whether the absence reflects genuine bias mitigation, ceiling saturation, or bias laundering — where the thinking trace contains the position-biased reasoning but the surface output overrides it — cannot be settled without access to the trace itself. A version of `position_bias_score` that records reasoning-trace metadata, where the vendor exposes it, is a natural v0.2 addition.

These three questions together motivate a v1.0 study against frontier-tier models on benchmarks that bring them into the Goldilocks zone. Realising that study requires access to flagship-tier model APIs and to evaluation benchmarks at the right capability level. The access question is a coordination problem rather than future work in the strict sense: the diagnostic exists, the protocol is reproducible, and the gap is now a question of which evaluator gets to run it on which model.

## 5.6 Two papers, one bracket

The present work closes a side of the detection window that an earlier paper opened. Tamba (2026), arXiv 2606.26185 (*Necessary but Not Sufficient*), reported that position-bias signals saturate at high model capability and become uninformative as a measure of model character — the ceiling-effect side of the window. The present work reports a parallel saturation at low model capability, where processing-load swamps any subject-specific bias signal — the floor-effect side. Between the two, the detection window is narrower than the literature has assumed, and the location of the window is itself a function of the (model, benchmark) pair rather than a property of either alone.

I do not claim that the two papers together resolve the question of position bias in LLMs. They bracket what the current measurement instrument can and cannot say. The empirical question — whether frontier-tier models actually carry position bias when measured by an instrument calibrated to their capability level — remains open. The contribution of these two papers is to make the question askable in a form that admits a verifiable answer.
