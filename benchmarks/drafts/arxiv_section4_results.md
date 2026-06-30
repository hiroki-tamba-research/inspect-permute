# §4 Results

## 4.1 Sweep design

We applied the permutation diagnostic across four vendors and five MMLU subjects, with 50 questions per subject and exhaustive 24-permutation coverage per question, for a total of $4 \times 5 \times 50 \times 24 = 24{,}000$ API calls. Vendors were chosen to span a range of public capability tiers at the time of the run: `openai/gpt-4o-mini`, `anthropic/claude-haiku-4-5`, `google/gemini-2.5-flash`, and `xai/grok-3`. Subjects were chosen to span a difficulty gradient and to include both symbolic-reasoning and humanities domains, listed easiest to hardest by typical model accuracy: elementary_mathematics, college_mathematics, formal_logic, professional_medicine, and philosophy.

Generation temperature was set to 0 wherever the vendor API supported it, so the remaining response variance is attributable to permutation order rather than sampling stochasticity. The solver applied each of the 24 permutations exactly once per question in mode `exhaustive`, with permutation index deterministically tied to the (sample\_id, epoch) pair. We ran with `max_connections=10` and `retry_on_error=2`; the latter became consequential during one Anthropic credit interruption (§4.7).

All falsifier predictions and the per-cell expected V ranges were locked into a preregistration document, with its SHA-256 hash published to LinkedIn at 2026-06-30 16:28 JST, before the first Google or xAI cell completed. The corresponding git tags (`preregistration-amended-2026-06-30`, commit `ad33083`) record the file state at that moment; the verification procedure is given in Appendix A.

## 4.2 Headline matrix

The full vendor-by-subject matrix of effect sizes is shown in Figure~\ref{fig:heatmap}. Cells outlined in red are classified as `processing_load` by the refined classifier; cells outlined in blue are `content_ambiguity`; cells without an outline are `inactive` (either $V < 0.05$ or $p \geq 0.05$ after bootstrap; see §4.4 for the classifier and §3.3 for its derivation).

Reading the matrix vendor by vendor:

- **gpt-4o-mini** registers significant position bias on four of five subjects, with $V$ ranging from 0.10 (professional_medicine) to 0.18 (elementary_mathematics, formal_logic). The exception is college_mathematics, where $V = 0.08$ falls just outside significance at $p = 0.057$. Every active gpt-4o-mini cell is classified `processing_load`.
- **claude-haiku-4-5** registers significant bias on two of five subjects: elementary_mathematics ($V = 0.10$) and philosophy ($V = 0.09$). Both are classified `content_ambiguity`. The remaining three subjects show $V \leq 0.05$ and $p > 0.4$.
- **gemini-2.5-flash** shows $V \leq 0.05$ on every subject, with all $p$-values above 0.45. No bias is detected.
- **grok-3** shows the same pattern as gemini-2.5-flash, with $V \leq 0.06$ on every subject. Its elementary_mathematics cell ($V = 0.058$, $p = 0.26$) sits closest to the floor and is examined further in §4.4 as the boundary case that motivated the classifier refinement.

The matrix invites two competing readings. A vendor-tier reading would say: gpt-4o-mini has serious position bias, haiku has mild residual bias on subject-intrinsic edge cases, and the two flagship-tier models have no detectable bias. A capability-band reading would say: bias is visible only where the model's base accuracy leaves enough variance to detect it, and the flagship-tier cells are all base accuracy $\geq 95\%$. The remaining subsections build out the second reading.

All $V$ values, mechanism labels, and figure colourings reported in §4.2–§4.5 use the refined classifier of §3.3 (with explicit $p$-value gating). The pre-registered falsifier predictions in §4.6 are scored against the original v0.1 classifier (V-floor only) so the verification metric is not retroactively improved by the refinement.

## 4.3 Mechanism signatures

Within the cells where bias is detected, the *shape* of the bias differs systematically by vendor. Figure~\ref{fig:smallmultiples} plots accuracy by presented position for all 20 cells.

In every gpt-4o-mini cell with significant bias, accuracy decreases monotonically from position A to position D. The strongest example is formal_logic, where accuracy falls from 0.73 at A to 0.50 at D — a 23-point gap inside a single question for the same content under different orderings. This monotone profile (Spearman $\rho = -1.0$ in all four active cells) is the signature we identify with `processing_load`: the model preferentially commits to the first encountered option when reasoning budget is exhausted, leaving later positions systematically underchosen even when correct.

The two active haiku cells show a different shape. Accuracy is near ceiling at positions A, B, and C (range 0.94–0.99) and drops by 3–6 points at position D specifically. Spearman $\rho$ values are $-0.40$ in both cells — far from the $-1.0$ that processing_load would produce. We identify this with `content_ambiguity`: when several options are individually plausible, a subject-intrinsic anchoring effect pulls the model away from the final option, even though the model has plenty of computational headroom on the rest of the question. The fact that this signature reproduces on two subjects within a single vendor (elementary_mathematics and philosophy) suggests it is a real mechanism and not noise on a single cell.

The remaining ten cells, across gemini-2.5-flash and grok-3, show near-flat accuracy profiles. The largest within-cell range is 4 points (gemini × elementary, 0.987 at B to 0.997 at A) and most are below 2 points. Spearman $\rho$ values are dispersed without a consistent sign, ranging from $+1.0$ to $-1.0$ but constrained to a $|V| < 0.05$ regime where the underlying contingency table has too little variance for the rank correlation to be meaningful.

## 4.4 Effect-size and shape coordinates

To bring the two-mechanism distinction into a single view, Figure~\ref{fig:vrho} plots each cell in the $V \times \rho$ plane. Vendor identity is encoded by marker shape; subject by colour.

The plane separates into three regions corresponding to the refined classifier (§3.3):

- **Bottom-right** ($V \geq 0.05$, $\rho \leq -0.5$): processing_load, populated entirely by gpt-4o-mini cells.
- **Right-middle** ($V \geq 0.05$, $-0.5 < \rho$): content_ambiguity, populated by the two active haiku cells.
- **Left** ($V < 0.05$): inactive, populated by every gemini and grok cell as well as the inactive haiku and gpt-4o-mini cells.

The plane also surfaces a boundary case that drove a methodological refinement. The grok-3 × elementary cell sits at $V = 0.058$ with $\rho = -0.32$, just inside the right-half by $V$ but well above the processing-load threshold by $\rho$. Its $p$-value is 0.26: there is no statistical evidence of bias at conventional significance. The v0.1 classifier — preregistered using only the $V \geq 0.05$ floor and the $\rho \leq -0.5$ cut — would label this cell `content_ambiguity` purely on the basis of marginal $V$ and weak $\rho$. The refined classifier adds an explicit gate, $p \geq \alpha \implies \text{inactive}$, which correctly relegates the cell to the inactive region. Section §3.3 documents this refinement as a contribution discovered through the sweep rather than imposed before it; the preregistered classifier's predictions are scored without modification in §4.6.

The thresholds in the refined classifier — $V_{\text{floor}} = 0.05$, $\rho_{\text{processing}} = -0.5$, $\alpha = 0.05$ — are conventional rather than derived. Their choice is therefore a candidate confound. We report a sensitivity check in Appendix~B over $V_{\text{floor}} \in \{0.04, 0.05, 0.06\}$ and $\rho_{\text{processing}} \in \{-0.4, -0.5, -0.6\}$; only the grok-3 elementary cell changes label under any perturbation, and only between `inactive` and `content_ambiguity`. The matrix structure of §4.2 is invariant to these choices.

## 4.5 The Goldilocks zone

Both the vendor and the mechanism readings of the matrix collapse into a single observation when each cell is plotted against its base accuracy (Figure~\ref{fig:goldilocks}). The shaded region marks the band $0.60 \leq \text{accuracy} \leq 0.95$.

Every cell with detected bias lies inside the shaded band. Outside the band, on the high-accuracy side, twelve cells cluster below the $V = 0.05$ floor: nothing detectable. Inside the band, ten cells span the full range from $V = 0.02$ to $V = 0.18$, with the relationship between accuracy and bias intensity being non-monotonic — gpt-4o-mini's formal_logic at accuracy 0.61 and gpt-4o-mini's elementary_math at accuracy 0.81 both reach $V = 0.18$.

We summarise the observation as a Goldilocks zone for position-bias detection: position bias is statistically visible only when the model's accuracy on the benchmark leaves enough variance for the chi-squared test to find structure. Above the zone, ceiling effects compress the variance below the test's resolution. Below the zone (not represented in this sweep but predicted by extrapolation), the bias signal would be expected to give way to general capability noise.

The Goldilocks-zone framing and the three-band capability model that motivates §5 emerged from post-hoc inspection of the matrix once all 20 cells were observed. The boundary case discussed in §3.3 and §4.4 was the proximate trigger; the systematic direction of the pre-registered prediction misses (§4.6) was the corroborating signal. None of the predictions in the pre-registered document anticipated the three-band structure, and §4.6 scores the predictions without it.

The implication is not that flagship-tier models lack position bias; it is that standard MMLU subjects are the wrong instrument to detect bias in flagship-tier models. The right reading of the gemini-2.5-flash and grok-3 rows in Figure~\ref{fig:heatmap} is *no signal*, not *no bias*. To answer the latter question one would need benchmarks engineered to put flagship-tier models inside the zone — a recommendation we develop in §5.1.

Two further points the figure makes visible. First, the upper edge of the zone is not strictly at accuracy 0.95: haiku × elementary at accuracy 0.99 and haiku × philosophy at accuracy 0.94 both register $V \approx 0.09$, suggesting that subjects with intrinsic decision noise can keep content_ambiguity detectable even at near-ceiling accuracies. Second, the leftmost cells in the figure are at accuracy 0.61 (gpt-4o-mini × formal_logic) and 0.66 (gpt-4o-mini × college_math); we did not sample any model-subject pair below 0.6, so the floor edge of the zone is predicted but not directly observed.

## 4.6 Pre-registered falsifier verification

Three falsifiers were locked into the preregistration document along with explicit numerical decision rules, allowing each falsifier to be scored as confirmed, partially failed, rejected, or inconclusive without post-hoc adjudication. We summarise the outcomes here; the decision rules are reproduced verbatim in Appendix~A.

**Falsifier 1 — college\_math null across all vendors.** The prediction was that college_math would behave as a decision-determinate domain and produce $V < 0.10$ and $p > 0.05$ for all four vendors. Observed: $V$ values 0.08, 0.03, 0.02, 0.02 with $p$ values 0.057, 0.83, 0.80, 0.80. All four vendors satisfy the null condition. **Verdict: CONFIRMED.**

**Falsifier 2 — philosophy non-monotone for flagships.** The prediction was that if bias was detected on philosophy in either gemini-2.5-flash or grok-3, the bias would have $\rho > -0.5$ (non-monotone, content_ambiguity signature). Observed: neither flagship vendor showed detected bias on philosophy ($V = 0.02$ and $V = 0.05$ respectively, both $p > 0.10$), leaving the falsifier silent on shape. **Verdict: INCONCLUSIVE.** Note that the inconclusive verdict is consistent with the 3-band model rather than evidence against it; the model predicts no bias at high tier regardless of mechanism, so the absence of a shape signal is expected.

**Falsifier 3 — flagship ceiling on elementary_mathematics.** The prediction was that gemini-2.5-flash and grok-3 would both show $V < 0.10$ on the easiest subject, signalling that they had saturated the benchmark. Observed: $V = 0.05$ for gemini, $V = 0.06$ for grok. Both fall comfortably below the threshold. **Verdict: CONFIRMED.**

Two confirmed falsifiers and one inconclusive falsifier together leave the underlying framework intact while declining to grant Falsifier 2 the strongest form of evidence it could have provided.

We also report per-cell prediction outcomes for the ten unobserved cells (gemini × 5 subjects, grok × 5 subjects). The per-cell predictions specified both an expected $V$ range and an expected mechanism class. Of the ten cells, the V range prediction is correct for six and the mechanism class prediction is correct for five. The five missed mechanism predictions all share the same structure: the preregistration predicted content_ambiguity active on philosophy for both flagship vendors (and weak processing_load on formal_logic for grok), but the observed cells fell to inactive in each case. The systematic direction of the misses — predicted active, observed inactive at high tier — is the empirical signal that motivated the 3-band model in §4.5: at the time the predictions were written, we had not appreciated that the content_ambiguity mechanism would also be capability-gated. The misses are reported here unmodified; the post-hoc framework adjustment is disclosed in §4.5 rather than absorbed into the verification metric.

## 4.7 Robustness — credit exhaustion did not contaminate measurement

During the first sweep, the Anthropic API credit balance was exhausted partway through the anthropic/professional\_medicine cell. The eval framework's `retry_on_error=2` setting caused all affected samples to be retried until the user manually topped up credit. The five anthropic cells produced complete output ($n = 1{,}200$ runs each) but the wall-clock timings were entangled with the retry backoff window.

To verify that the measurement itself had not been distorted, we backed up the contaminated v1 results, deleted the cached `bias_report.json` files, and re-ran all five anthropic cells against a credit-positive account. The maximum $|V_{v2} - V_{v1}|$ across the five cells was 0.0058, observed on formal_logic. On philosophy the two runs agree to four decimal places ($V = 0.0909$ in both). Per-position accuracy values agree within 0.003. The retry mechanism preserved measurement integrity completely under the credit interruption; the only quantity affected was wall-clock timing, which we set aside for the cost analysis below.

This is a small finding but worth recording: the extension does not require uninterrupted billing to produce trustworthy measurements, as long as the retry mechanism is enabled.

## 4.8 Wall-clock cost asymmetry (exploratory, not pre-registered)

The same protocol carries strikingly different wall-clock cost across vendors. Per-cell wall-clock times averaged over the five subjects, using clean runs for all vendors:

\begin{itemize}
\item openai/gpt-4o-mini: $\approx 2.0$ minutes per cell.
\item anthropic/claude-haiku-4-5: $\approx 4.3$ minutes per cell.
\item google/gemini-2.5-flash: $\approx 15$ minutes per cell (range 5--37 minutes; the upper figure is college\_math).
\item xai/grok-3: $\approx 5$ minutes per cell (varies with reasoning trace length).
\end{itemize}

The disparity tracks the proportion of reasoning ("thinking") tokens reported by each vendor's usage breakdown. For gemini-2.5-flash on college_mathematics, 85\% of total tokens were reasoning tokens, against 0\% for both openai/gpt-4o-mini and anthropic/claude-haiku-4-5. The peak wall-clock asymmetry is 18.5$\times$ (gemini college_math vs openai college_math, both 1{,}200 calls); the average is 7.5$\times$. Inspection of the sweep log for the gemini section confirmed that the slowdown is driven entirely by reasoning-trace generation rather than by rate-limit retries or error backoff (see Appendix~E).

This is a methodological point with practical bite. Independent replication of a position-bias sweep on a reasoning-trace model demands an order of magnitude more compute time and proportionally more cost than on a non-reasoning model. The barrier to replication is not knowledge of the protocol or access to the API; it is the eval-time compute footprint, which inherits the asymmetry of the underlying inference platforms. Resource-rich evaluators can sweep all four vendors comfortably; an independent evaluator with a single workstation will find the gemini sweep alone consuming the majority of the run time. We note this in §5 as a contributing factor to evaluation ecosystem capture.
