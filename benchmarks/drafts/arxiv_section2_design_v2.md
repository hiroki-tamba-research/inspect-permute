# §2 The permutation diagnostic — design

## 2.1 Why permutations rather than shuffles

Most published position-bias measurements on MCQ benchmarks use a single shuffle. Each question gets presented to the model once, with the answer order drawn randomly~\cite{zheng2024,pezeshkpour2024,wang2024beyond}. The vendor reports an accuracy number and a permutation invariance number, usually as a single proportion. The protocol is cheap. It also confounds three sources of variation in the model's response.

The first is genuine position bias: the model systematically prefers some presented positions over others, even controlling for content. The second is question-level content noise: some questions are harder than others, and a single shuffle samples one ordering out of $k!$ without telling us whether the model's answer would have changed under a different one. The third is sampling noise on the eval set itself. With $N$ questions, the standard error on accuracy alone is already $\sqrt{p(1-p)/N}$, which dominates anything the position effect might add once $V$ falls below about 0.10.

A single-shuffle protocol cannot pull these three apart. If the model gets 80\% right under one shuffle and 78\% under another, the gap could be position bias on a few sensitive questions or noise on the eval set. Worse, the protocol cannot distinguish "the model is biased" from "the benchmark exposes bias," which turns out empirically to be the distinction that matters (§4.5).

Exhaustive permutation is the natural alternative. For a $k$-option question I run all $k!$ orderings against the same model and record which presented position the model chose each time. The contingency table over (presented position of correct answer) $\times$ (correct / incorrect) is no longer a single draw from a noisy process. It is a complete enumeration of the response surface under the $k!$ permutations. For $k = 4$, the case for MMLU and most MCQ benchmarks, that means 24 calls per question. The cost is exactly $k!$ times a single-shuffle protocol, manageable for the question counts typical of bias studies.

## 2.2 Epoch-as-permutation-slot

The inspect\_ai framework already supports running each sample multiple times via its `epochs` parameter, originally designed for reducer-style accuracy estimation. I reuse the mechanism for a different purpose: each epoch carries a different permutation index. In exhaustive mode the index is `(epoch - 1) % k!`, so the user requests `Epochs(k!)` and gets every permutation exactly once per question. In sample mode the index is drawn from a `(seed, sample_id, epoch)` triplet via Python's `Random`, so each `(question, epoch)` pair maps to a deterministic permutation, but the permutation is not constrained to the exhaustive cycle.

This choice keeps `inspect_permute` a strict drop-in for the framework's `multiple_choice` solver. Datasets need no modification. The scoring pipeline is unchanged downstream of the new solver. The existing `original_position` invariant on each `Choice` continues to hold, so the framework's built-in unshuffling logic still works on the eval log. The only downstream component that changes is the scorer, which I replace with one that records per-run position metadata. Everything else — dataset loader, prompt template, model adapter, result writer — is the same code as a non-permuted run.

The deterministic mapping has two practical advantages beyond architectural cleanliness. First, the permutation applied to question $q$ at epoch $e$ can be reconstructed from the eval log without storing the permutation explicitly. Second, the same `(seed, sample_id, epoch)` triplet produces the same permutation across runs, which makes the diagnostic reproducible in the strict sense: an independent re-runner gets bit-exact agreement on which permutations were tried.

## 2.3 Why Cramér's V

The chi-squared test on the contingency table answers the question I actually care about: are accuracy and presented position independent? Under the null of independence, the test statistic has a known distribution, and the $p$-value gives a calibrated decision rule.

But $p$ alone is not enough to compare cells across vendors or subjects. The chi-squared statistic scales with $N$, so a marginal effect on a large eval set produces the same $p$-value as a large effect on a small one. For cross-cell comparison the report needs an effect size invariant to sample size.

Cramér's V provides exactly this. $V = \sqrt{\chi^2 / (N \cdot (\min(r,c) - 1))}$. For $k \times 2$ tables with $N = 1{,}200$ runs per cell, the formula reduces to $V = \sqrt{\chi^2 / N}$. $V$ ranges from 0 (perfect independence) to 1 (perfect association). It does not depend on the chi-squared distribution's degrees of freedom and so makes cells with different $k$ directly comparable.

I deliberately avoid the Yates continuity correction for tables with $\text{dof} \geq 2$, because the correction's conservative bias becomes substantial on the $k=4$ tables I use and would not match a literature comparison anyway. Tables that fall to the $2 \times 2$ case (degenerate cell) are reported with $V = 0$ rather than corrected, since the chi-squared statistic itself is then unreliable for inferential use.

## 2.4 Shape diagnostics

The chi-squared test reports whether bias is present; it does not report what kind. Position bias literature has noted at least two patterns~\cite{wang2024beyond,pezeshkpour2024}: a monotone preference for early presented positions (the model commits to the first plausible option) and a non-monotone anchoring effect (the model avoids the final option even when it has spent ample reasoning budget on the question). The contingency table contains the information needed to distinguish these. The chi-squared statistic compresses it away.

I add Spearman's rank correlation $\rho$ between presented position $(0, 1, \ldots, k-1)$ and accuracy at that position as a shape diagnostic. A model whose accuracy decreases monotonically with position has $\rho \to -1$. A model whose accuracy drops only at the final position has $\rho$ near 0 with possibly a small magnitude. A model with no positional structure has $\rho \approx 0$ and $V \approx 0$ together. The combination of $V$ and $\rho$ separates the two known patterns more reliably than either alone.

I use $\rho$ descriptively, not inferentially. With $k = 4$ positions, the Spearman test cannot reach conventional significance even for $\rho = -1.0$. The number of items is too small. The bootstrap CI on $\rho$ computed over the per-run records (1{,}000 resamples) is therefore an honest precision statement, not a hypothesis test. A cell with $V \geq 0.05$ and $p < 0.05$ is classified by the value of $\rho$ alone, with no claim that the $\rho$ value itself is statistically distinguishable from any other.

## 2.5 An IRT parallel, used with care

The phenomenon I observe — that bias signal magnitude depends on a measurement instrument's resolution relative to the underlying construct — has a well-developed precedent in Item Response Theory. Lord (1952) and Birnbaum (1968) characterised item discriminability as the property of a test item that determines how much information the item provides about a latent ability~\cite{lord1952,birnbaum1968}. Items with low discriminability are uninformative regardless of the test-taker's ability. Items with high discriminability produce sharp differences in response probability across the ability range.

The structural parallel is direct. A bias-detection instrument with low discriminability — for instance, an easy benchmark — cannot tell a strongly biased model from an unbiased one, because both produce nearly identical surface behaviour. A high-discriminability instrument can. The Goldilocks zone I report in §4.5 is in this sense an empirical statement about the discriminability of standard MMLU subjects as bias detectors.

I borrow the conceptual frame from IRT but not the formal model. Classical IRT presupposes a latent trait — the test-taker's ability — that gets estimated through the response pattern. Language models are not test-takers in this sense. They have no stable latent ability the response pattern reveals, only a parameterised function whose outputs are conditional on the prompt. The mechanism by which position cues affect the response is also different. In human testing, latent-trait estimation noise produces a response distribution that the bias acts on probabilistically. In LLMs, the position information enters through attention weights on the prompt tokens and influences generation directly. The phenomena are parallel. The mechanisms are independent. I adopt the IRT vocabulary to make the underlying problem legible to readers from the measurement tradition, but the inferential apparatus of IRT does not transfer.
