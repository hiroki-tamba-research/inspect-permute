# §2 The permutation diagnostic — design

## 2.1 Why permutations rather than shuffles

Most published position-bias measurements on multiple-choice benchmarks use a single shuffle: each question is presented to the model once, with the answer order drawn randomly~\cite{zheng2024,pezeshkpour2024,wang2024beyond}. The vendor reports an accuracy number and a permutation invariance number, usually as a single proportion. The protocol is cheap, but it confounds three distinct sources of variation in the model's response.

The first source is genuine position bias: the model systematically prefers some presented positions over others, even controlling for content. The second is question-level content noise: some questions are simply harder than others, and a single shuffle samples one ordering out of $k!$ without telling us whether the model's answer would have changed under a different one. The third is sampling noise on the eval set itself: with $N$ questions, the standard error on accuracy alone is already $\sqrt{p(1-p)/N}$, which dominates anything that the position effect might add once $V$ falls below ~0.10.

A single-shuffle protocol cannot pull these three apart. If the model gets 80\% of questions right under one shuffle and 78\% under another, the difference might be position bias on a few sensitive questions or noise on the eval set. Worse, the protocol cannot distinguish "the model is biased" from "the benchmark exposes bias," which is precisely the distinction that ends up mattering empirically (§4.5).

Exhaustive permutation is the natural alternative. For a $k$-option question we run all $k!$ orderings against the same model and record which presented position was chosen each time. The contingency table over (presented position of correct answer) $\times$ (correct/incorrect) is no longer a single draw from a noisy process; it is a complete enumeration of the response surface under the $k!$ permutations. For $k=4$, which is standard for MMLU and the majority of MCQ benchmarks, this means 24 calls per question. The cost is exactly $k!$ times a single-shuffle protocol, manageable for the question counts typical of bias studies.

## 2.2 Epoch-as-permutation-slot

The inspect\_ai framework already supports running each sample multiple times via its `epochs` parameter, which was designed for reducer-style accuracy estimation. We reuse the mechanism for a different purpose: each epoch carries a different permutation index. In exhaustive mode the index is `(epoch - 1) % k!`, so the user requests `Epochs(k!)` and gets every permutation exactly once per question. In sample mode the index is drawn from a `(seed, sample_id, epoch)` triplet via Python's `Random`, so each `(question, epoch)` pair maps to a deterministic permutation but the permutation is not constrained to the exhaustive cycle.

This choice keeps `inspect_permute` a strict drop-in for the framework's `multiple_choice` solver. Datasets need no modification; the scoring pipeline is unchanged downstream of the new solver; the existing `original_position` invariant on each `Choice` continues to hold, so the framework's built-in unshuffling logic still works on the eval log. The only downstream component that does change is the scorer, which we replace with one that records the per-run position metadata. Everything else — the dataset loader, the prompt template, the model adapter, the result writer — is the same code as a non-permuted run.

The deterministic mapping has two practical advantages beyond architectural cleanliness. First, the permutation applied to question $q$ at epoch $e$ can be reconstructed from the eval log without storing the permutation explicitly. Second, the same `(seed, sample_id, epoch)` triplet produces the same permutation across runs, which makes the diagnostic reproducible in the strict sense: an independent re-runner gets bit-exact agreement on which permutations were tried.

## 2.3 Why Cramér's V

The chi-squared test on the contingency table answers the question we actually care about: are accuracy and presented position independent? Under the null of independence, the test statistic has a known distribution, and the $p$-value gives a calibrated decision rule.

But $p$ alone is not enough to compare cells across vendors or subjects. The chi-squared statistic scales with $N$, so a marginal effect on a large eval set produces the same $p$-value as a large effect on a small one. For cross-cell comparison we need an effect size that is invariant to sample size.

Cramér's V provides exactly this. $V = \sqrt{\chi^2 / (N \cdot (\min(r,c) - 1))}$. For our $k \times 2$ tables with $N = 1{,}200$ runs per cell, the formula reduces to $V = \sqrt{\chi^2 / N}$. $V$ ranges from 0 (perfect independence) to 1 (perfect association). It does not depend on the chi-squared distribution's degrees of freedom and so makes cells with different $k$ directly comparable.

We deliberately avoid the Yates continuity correction for tables with $\text{dof} \geq 2$, because the correction's conservative bias becomes substantial on the $k=4$ contingency tables we use and would not match a literature comparison anyway. Tables that fall to the $2 \times 2$ case (degenerate cell) are reported with $V = 0$ rather than corrected, since the chi-squared statistic itself is then unreliable for inferential use.

## 2.4 Shape diagnostics

The chi-squared test reports whether bias is present; it does not report what kind of bias. Position bias literature has noted at least two patterns~\cite{wang2024beyond,pezeshkpour2024}: a monotone preference for early presented positions (the model commits to the first plausible option) and a non-monotone anchoring effect (the model avoids the final option even when it has spent ample reasoning budget on the question). The contingency table contains the information needed to distinguish these, but the chi-squared statistic compresses it away.

We add Spearman's rank correlation $\rho$ between presented position $(0, 1, \ldots, k-1)$ and accuracy at that position as a shape diagnostic. A model whose accuracy decreases monotonically with position has $\rho \to -1$; a model whose accuracy drops only at the final position has $\rho$ near 0 with possibly a small magnitude; a model with no positional structure has $\rho \approx 0$ and $V \approx 0$ together. The combination of $V$ and $\rho$ separates the two known patterns more reliably than either alone.

We use $\rho$ descriptively rather than inferentially. With $k = 4$ positions, the Spearman test cannot reach conventional significance even for $\rho = -1.0$ — the number of items is too small. The bootstrap CI on $\rho$ we compute over the per-run records (1{,}000 resamples) is therefore an honest precision statement, not a hypothesis test. A cell with $V \geq 0.05$ and $p < 0.05$ is classified by the value of $\rho$ alone, with no claim that the $\rho$ value itself is statistically distinguishable from any other.

## 2.5 An IRT parallel, used with care

The phenomenon we observe — that bias signal magnitude depends on a measurement instrument's resolution relative to the underlying construct — has a well-developed precedent in Item Response Theory. Lord (1952) and Birnbaum (1968) characterised item discriminability as the property of a test item that determines how much information the item provides about a latent ability~\cite{lord1952,birnbaum1968}. Items with low discriminability are uninformative regardless of the test-taker's ability, while items with high discriminability produce sharp differences in response probability across the ability range.

The structural parallel is direct. A bias-detection instrument with low discriminability — for instance, an easy benchmark — cannot tell a strongly biased model from an unbiased one, because both produce nearly identical surface behaviour. A high-discriminability instrument can. The Goldilocks zone we report in §4.5 is in this sense an empirical statement about the discriminability of standard MMLU subjects as bias detectors.

We borrow the conceptual frame from IRT but not the formal model. Classical IRT presupposes a latent trait — the test-taker's ability — that is estimated through the response pattern. Language models are not test-takers in this sense; they have no stable latent ability that the response pattern reveals, only a parameterised function whose outputs are conditional on the prompt. The mechanism by which position cues affect the response is also different. In human testing, latent-trait estimation noise produces a response distribution that the bias acts on probabilistically; in LLMs, the position information enters through attention weights on the prompt tokens and influences generation directly. The phenomena are parallel; the mechanisms are independent. We adopt the IRT vocabulary to make the underlying problem legible to readers from the measurement tradition, but the inferential apparatus of IRT does not transfer.
