# CFEM USENIX Security 2027 — R28 Abstract Revision

## Scope

R28 changes only the Abstract and the bibliography filename required by the
renamed integrated source. The title, Introduction, theory, system,
evaluation, appendices, figures, bibliography entries, and retained numerical
results are unchanged.

## Revised Abstract

```latex
\begin{abstract}
Optimizing metric differential privacy (mDP) only at anchors leaves the
released mechanism undefined and uncertified between anchors.  We present
\CFEM, a synthesis, certification, and deployment framework for finite-output
mDP on continuous polyhedral domains.  \CFEM represents mechanisms as
post-quantization piecewise-linear (P1) fields and derives an exact
occupation-measure lift with a strong zero-normal-flux
$H(\operatorname{div})$ dual.  The mathematical P1 upper and RT0/BDM1 lower
optima converge to the unrestricted continuous finite-report optimum.  The
certificate hierarchies support exact local gaps and rational replay; under
stated assumptions, they admit an $O(h)$ corrected bracket together with
$O(h^2)$ one-sided rates.  The theory covers nonconvex domains and obstacles;
the reference runtime accepts signed releases on connected two-dimensional
meshes with one boundary component and binds the audited field to its
authorization history.

On a controlled problem with 128 triangles, RT1/Bernstein leaves a certified
width of \RElevenRTOneWidth{}, \RElevenRTOneReduction{} narrower than RT0.
Across nine matched pure-mDP controls, \CFEM has
\RSixteenCFEMMedianExcess{} median excess over the node-LP lower bound and
lower loss than AIPO-port, ConstOPT-port, EM, and EM+BR.  Under the declared
prior-weighted minimum-change P1 repair, it has
\RTwentyOneRepairGainRange{} lower loss across
\RTwentyOneRepairRows{} retained LP-Grid-port, LP+BD-port, and VLP-CR-port
fields.  On matched city orthotopes, it also has lower loss than the
independently replayed selected AIPO-port fields in all nine rows.  Exact
replay rejects all four injected defects; the rare and infinite cases receive
0/\RSixteenAuditorTrials{} detections from each paper-derived categorical
auditor specialization at the frozen
\RSixteenAuditorBudget{}-sample budget.
\end{abstract}
```

## Reviewer-facing changes

1. Defines piecewise-linear (P1) fields at first use.
2. Uses the manuscript's exact “occupation-measure lift” terminology.
3. Separates convergence of the mathematical P1 and RT0/BDM1 optima from the
   conditional rate claims.
4. States the signed-release runtime boundary literally and preserves the
   single-boundary implementation scope.
5. Contextualizes the RT1/Bernstein width as 91.3% narrower than RT0.
6. Uses the declared prior-weighted minimum-change repair wording rather than
   implying a broader or independently certified repair optimum.
7. Preserves all `-port` evidence qualifiers and uses plural selected AIPO-port
   fields for the nine city rows.
8. Uses pass/reject language for exact replay and ends on the strongest
   assurance result.
9. Removes the organizational sentence about where internal ablations appear.

## Verification summary

- Main-body sentinel: page 13.
- Complete PDF: 30 pages, U.S. letter, unencrypted.
- No LaTeX errors, undefined citations/references, duplicate labels, or
  overfull boxes.
- All fonts are embedded.
- Submission-guard tests: 5/5 passed.
- The deliberately unset artifact URL correctly blocks a submission build.
- Visual inspection of pages 1–3 found no clipping, overlap, or broken glyphs.
- Render comparison against R27 changed only page 1.
- A clean build from the delivered source ZIP is raster-identical to the
  delivered PDF on all 30 pages.
- ZIP integrity test passed.
