# Appendix B — Classifier threshold sensitivity

The refined classifier (§3.3) uses three numerical thresholds: $V_{\text{floor}} = 0.05$, $\rho_{\text{processing}} = -0.5$, and $\alpha = 0.05$ for the chi-squared significance gate. These are conventional choices in effect-size and rank-correlation analysis, not derived from a deeper theory of position bias. The reliability of the matrix classification in §4 therefore depends on whether the cell labels are stable under reasonable perturbations of the cuts.

We report a $3 \times 3$ sensitivity sweep over $V_{\text{floor}} \in \{0.04, 0.05, 0.06\}$ and $\rho_{\text{processing}} \in \{-0.4, -0.5, -0.6\}$, holding $\alpha = 0.05$. The $\alpha$ gate is treated separately at the end of this appendix.

## $V_{\text{floor}}$ and $\rho_{\text{processing}}$ sweep

For each of the nine threshold combinations, every 20-cell matrix entry is re-classified using the refined classifier rule (`inactive` if $V < V_{\text{floor}}$ or $p \geq \alpha$; `processing_load` if $V \geq V_{\text{floor}}$ and $\rho \leq \rho_{\text{processing}}$ and $p < \alpha$; `content_ambiguity` otherwise). The result is a single label per cell per threshold combination.

Of the 20 cells, 19 carry the same label across all nine combinations. The one exception is `xai/grok-3 × elementary_mathematics`, the boundary case identified in §3.3 and §4.4. Its labels under each combination:

| $V_{\text{floor}}$ | $\rho_{\text{processing}} = -0.4$ | $\rho_{\text{processing}} = -0.5$ | $\rho_{\text{processing}} = -0.6$ |
|---|---|---|---|
| 0.04 | inactive ($p \geq \alpha$ gate) | inactive | inactive |
| 0.05 | inactive | inactive | inactive |
| 0.06 | inactive ($V < V_{\text{floor}}$) | inactive | inactive |

Under the refined classifier the cell is `inactive` everywhere in the swept region, because the $\alpha$ gate at $p = 0.26 \gg 0.05$ dominates. Under the preregistered v0.1 classifier (no $\alpha$ gate), the same cell would shift between `inactive` and `content_ambiguity` depending on $V_{\text{floor}}$:

| $V_{\text{floor}}$ | v0.1 classifier on grok × elementary |
|---|---|
| 0.04 | content\_ambiguity |
| 0.05 | content\_ambiguity (marginal: $V = 0.058$) |
| 0.06 | inactive |

This is the same instability that motivated the refinement in §3.3. The refined classifier removes it.

## Effect on §4 reported quantities

The mechanism labels reported in §4.2–§4.5 are invariant to threshold perturbation in the swept region. Specifically:

- All four `processing_load` cells (gpt-4o-mini × elementary, formal\_logic, professional\_medicine, philosophy) remain `processing_load` for every combination. Their Spearman $\rho$ values are $-1.0$, comfortably below all three $\rho_{\text{processing}}$ candidates.
- Both `content_ambiguity` cells (haiku × elementary, haiku × philosophy) remain `content_ambiguity` for every combination. Their $\rho$ values are $-0.40$, above all three $\rho_{\text{processing}}$ candidates, and their $V$ values are $\geq 0.09$, comfortably above all three $V_{\text{floor}}$ candidates.
- The 12 cells classified `inactive` in §4.2 remain `inactive` under every combination, either because $V < V_{\text{floor}}$ for all candidates or because $p \geq \alpha$.

The matrix labels of Figure~\ref{fig:heatmap}, the cluster structure of Figure~\ref{fig:vrho}, and the Goldilocks-zone shading of Figure~\ref{fig:goldilocks} are unchanged across the swept region.

## Significance threshold $\alpha$

The chi-squared $\alpha$ gate is treated separately because relaxing $\alpha$ would shift several `inactive` cells into the active region. At $\alpha = 0.10$ (a more permissive cut), the gpt-4o-mini × college\_mathematics cell ($V = 0.079$, $p = 0.057$) would cross into `processing_load`, and gemini × elementary ($V = 0.052$, $p = 0.49$) and grok × elementary ($V = 0.058$, $p = 0.26$) would remain `inactive` (their $p$-values are still well above 0.10). At $\alpha = 0.01$ (a more conservative cut), no currently-active cell drops out, because the four `processing_load` cells have $p \leq 0.01$ and both `content_ambiguity` cells have $p \leq 0.02$.

The choice of $\alpha = 0.05$ is therefore conservative with respect to the three flagship cells (none of which approach significance under any conventional cut) and modestly permissive with respect to the gpt-4o-mini × college\_math borderline case (which is reported as `inactive` in §4.2 but would change label under a relaxed criterion).

## Summary

The Goldilocks zone observation, the two-mechanism distinction, and the three-band capability model do not depend on the specific values of $V_{\text{floor}}$, $\rho_{\text{processing}}$, or $\alpha$ chosen for the refined classifier within the swept region. The only label flip in the swept region is the boundary case the refinement was designed to handle. The §4.6 per-cell prediction hit rate, by contrast, depends on the *preregistered* classifier (v0.1, $V$-floor only) and is reported without modification; the refined classifier appears in the figures and the §4.2 main text but is not retroactively applied to the verification metric.
