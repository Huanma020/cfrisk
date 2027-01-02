# Review received 2026-12-28 (score 3) and plan per point

Passed on by the user through another session at 12:35 CST with the words: "这是给metacfr-s的review，让他跑完实验看一下这些问题怎么改".
The review was written against the paper before the A88/A86 updates. Summary of its points (full text: transcript of the
rn00 session / the user's chat) and what to do. Status as of 15:25 CST, rn00 session.

## W1 Missing simple baseline (alpha = 1, learn beta only; fixed shrinkage) : DONE 2026-12-28 (rn05 session)
Experiment A90 (rn00). Table now in the paper: the block "Fixed or one learned coefficient" of tab:main (Section 5.2) with
(1,0), (1,0.25), (1,0.5), (1,beta(x)), (alpha(x),1) and TwinPrior (alpha(x),beta(x)) for Meta-World unseen tasks and the three
ManiSkill source settings (MW <- ManiSkill: not run for these rows, marked "--"), plus reference row "alpha = 1, best beta"
(0.791 / 0.549). Bold = best learned row per column: (1,beta(x)) 0.774 on Meta-World, (alpha(x),1) 0.569 for ManiSkill <- MW;
TwinPrior is not bolded there. Paragraph "One coefficient or two" (5.5) rewritten around the table, with the task-clustered
interval of full - (1,beta(x)) = -0.002 [-0.005, -0.001]; abstract already says the Meta-World gain comes from beta alone.
Repositioned claim kept: which coefficient matters depends on the system and the logs do not say which.
## W2 Rigor of the propositions : DONE 2026-12-28 (rn05 session)
Main-text statements (done on rn00) plus two missing assumptions added in a few words: Prop. 1 "for a model exact on logged
actions" (alpha* = rho alpha_1 needs it); Prop. 2 "Sigma the common covariance of eps_a and eps_a'" (the proof uses it).
Appendix A rewritten to match: common assumptions stated once (policy and choice of a' independent of the disturbance given z,
finite second moments); Eq. (3) with explicit decoupling of the alpha and beta problems; Prop. 1 with the Rosenblatt
representation (the old coordinate-wise quantile transform did not give the joint law), the coupling, decoupled normal equations,
positive-probability no-support condition for beta*, and a derivation of the model-error remark (shared model error pulls
alpha* towards 1); Prop. 2 with the full expansion including (1/2) E d'Hd, the order condition ||d|| = O(sigma^2) under which it is
dropped, remainder under bounded third derivatives, and why the statement is restricted to alpha in [0,1] (the add-back noise
(1 - alpha^2) Sigma exists only for alpha <= 1); Prop. 3 labelled an idealised random-effects analysis with its assumptions
(exact comparability, independence, per-system best constants) and that it does not cover boosted trees or the alternating fit.
## W3 No comparison with ART (arXiv 2612.09871) : DONE 2026-12-28 (rn05 session; A91)
Implemented ART's linear correction K = (B + A D_a)(B + D_a + N)^-1 from factual residuals only (scripts/sys_art.py; adaptation
to continuous actions / state observations listed in its docstring and in Appendix B "Adaptive residual transport"; checks in
tests/test_sys_art.py: b = a gives residual reuse, ART's own synthetic model 0.42 -> 0.68). Result (negative for ART): median R2
Meta-World 0.521 (rr 0.566, above rr on 5/240), ManiSkill 0.503 (rr 0.493, 13/63); hindsight best of its three maps 0.569 / 0.515.
TwinPrior better on 220/240 (+0.237, task-clustered CI [+0.174, +0.296]) and 48/63 (Meta-World sources).
Paper: new main table tab:main (Section 5.2) holds the factual-only rows (model, rr, calibration slope, ART), source constants,
TwinPrior and best constants for all five transfer settings; it replaces Table xeng. Paragraph "Adaptive residual transport"
in 5.2; related work and limitations updated ("We did not implement ART" removed). To keep 9 pages the pilot subsection 5.6 was
compressed (details stay in Appendix C) and a few paragraphs shortened.
## W4 All 240 systems are development results; task-clustered intervals : DONE 2026-12-28 (rn05); sealed series scored once, P1-P7 all pass (A92)
- Task-clustered bootstrap (2000 resamples over tasks, all systems of a drawn task kept) now in:
  * Figure fig_lso: 95% intervals of the residual-reuse and TwinPrior medians for every column (scripts/paper_figs_ab.py, helper tci).
    The interval of TwinPrior - residual reuse excludes zero for every left-out value; narrowest block length 8 [+0.018, +0.080];
    unseen tasks [+0.141, +0.252] (log: logs/paper_figs_ab_w4.log).
  * Figure fig_fewshot: error bars on the median curves (a) and bands on the shares (b).
  * Table tab:main: row "minus residual reuse, 95% CI" for all five columns (scripts/tab_main_ci.py -> reports/tab_main_ci.txt;
    ManiSkill has only 7 task clusters, stated in the caption).
  * Section 5.2/5.4 text and Appendix B "Gain level by split": intervals for Table tab:gain (scripts/tab_gain_ci.py ->
    reports/tab_gain_ci.txt): gain head vs rr RMSE -0.79 [-1.10, -0.53], mean-gain error ratio 0.77 [0.65, 0.86], selection
    +0.042 [+0.029, +0.059]; sampled transport selection -0.001 [-0.010, +0.008] (contains zero).
- Sealed series (PROTOCOL_POP.md): DONE 2026-12-28. User adopted the draft thresholds; tags pop-protocol-1/-1a/-1b; 148 systems;
  scored once; P1-P7 all pass; beta-only and ART added before scoring without thresholds (beta-only ties TwinPrior on
  Meta-World: 0.772 vs 0.771; ART 0.526). Numbers: ASSUMPTIONS.md A92; paper Section 5.5 and Appendix C.
  The paper still says the population results are development results.
## W5 State gains do not become better decisions : ADDRESSED by A88 (gain head: selection 0.240 -> 0.290, 76% of evaluations;
paper Section 5.4 updated), with its limits (H=1, H=8, order of gains, development data only).
## W6 "Three engines" is wrong (Meta-World and RoboMimic are both MuJoCo) : MOSTLY FIXED
Table xeng now is Meta-World (MuJoCo) <-> ManiSkill (PhysX) with a 63-system population (0.493 -> 0.550, 48/63). Still to fix:
appendix paragraph "Coefficients on three engines" -> "three benchmarks (two engines)"; any other "third engine" wording
(grep "engine" in paper/main.tex, e.g. the contributions item about the pilot); RoboMimic row is a leave-one-benchmark-out result.

## Applied to paper/main.tex at 15:30 CST (builds, main text ends on p. 9)
W1 paragraph + abstract sentence; W2 wording of Propositions 1-3 (assumptions, dropped quadratic term, alpha in [0,1],
idealised status of Prop. 3) in the main text only: the appendix proofs still need the same changes; W6 wording
("benchmarks", RoboMimic also MuJoCo). To fit the page limit, "Context that did not help" moved to Appendix B and the
RoboMimic transfer sentence was removed from Section 5.5 (numbers remain in ASSUMPTIONS and the old table in git history).
Open: W1 table, W2 appendix, W3 ART baseline, W4 sealed series + task-clustered intervals in the figures.

## Added 2026-12-28 evening (rn05 session): image world models and CWM benchmarks (A89) in the paper
Not a review point, but it bears on the scope claims: Appendix C + paragraph "Image world models" report that (i) on the CWM
benchmarks residual reuse is nearly optimal, beta* > 1, and the state-population TwinPrior fails zero-shot (0.34-0.70 vs 0.89-0.97);
(ii) on 48 image systems TwinPrior beats residual reuse on 43-48/48 but is only 0.01-0.04 above constants fitted on the same sources.
Limitations, abstract and conclusion say so.

Update 2026-12-29 (user: "cwm为主吧"): the paper's main experiment is now the 240-system CWM image population (A93); the MLP
state population is Appendix B plus Sec. 5.5. Effect on the review points: W1 (alpha,beta rows) and W3 (ART) are answered in the new
Table 2 for image models and state models side by side (both coefficients needed with image models; beta-only suffices with state
models; ART below residual reuse in both); W4 intervals are task-clustered throughout. Claim is smaller: +0.018 over two source
constants with image models; sealed evidence exists for state models only.

Update 2026-12-30: image population now 340 systems with block lengths up to 32 (predictor alone explains 0 to 0.36 of the
counterfactual increment). W1: with image models alpha-only is within 0.005 of the full prior, beta-only is 0.04 below; with state
models the reverse (Table 2). W3: ART 0.475, above residual reuse on 60/340. New honest limits: 10/340 systems below residual reuse;
image-trained prior still below residual reuse on the three clean published benchmarks.

## Added 2026-12-30: sealed image series (A98/A99) and benchmark follow-ups (A97)
- The image population (main experiment) now has its own sealed test: criteria I1-I6 adopted by the user, tag img-protocol-1,
  120 new systems, scored once, all six pass (TwinPrior 0.584 vs residual reuse 0.519, 113/120; constants 105/120; new values
  55/60; feature space 120/120; gap closed 88 %; gain-head selection 117/120). This closes the remaining part of W4 for images.
- Still true and stated in the paper: alpha-only is within 0.004 of the full prior on image models; no new tasks in either
  sealed series; residual reuse stays best on the clean CWM benchmarks without twins (30 target twins beat it).

## Added 2026-12-30 (late): headroom (A100) and a second engine with image models (A101)
- W6 / generality: 84 image systems in ManiSkill; the prior trained on Meta-World only is above residual reuse on 84/84
  (0.213 -> 0.390; constants 0.304; best 0.430). One evaluation, not sealed. Alpha-only does as well there.
- "Why two numbers": richer maps fitted on 1,000 target twins gain a median 0.008-0.019 (linear) and 0.010 (trees).
- 2026-12-31 A104: encoder-family limitation closed (MAE 55/60, SigLIP 2 58/60 above residual reuse; see ASSUMPTIONS A104).
- 2026-12-31 A105: independent reading 3/6; gain-head ablation (negative) and model-strength analysis added; see ASSUMPTIONS A105.
- 2026-12-31 A106: four times the logged data does not strengthen counterfactual model predictions; prior unchanged (ASSUMPTIONS A106).
- 2027-01-01 A107: Table 5 vs Appendix F mismatch explained (two normalisations) and unified; Appendices B/G reworded.
- 2027-01-01 A108: log-only baselines on images added (reviewer point on thin baselines).
- 2027-01-01 A109: benchmark weakness addressed by a log-only coverage check (post hoc, disclosed).
- 2027-01-01 A110: second independent reading 3/6; simpler-rule baselines and K curve added; coupling caveat stated.

## 2027-01-02 Branch paper-v2: review log (user rule from this date: each round = three independent reviewers, one fixed prompt, median counts; target median >= 4; no prompt changes, no picking reviewers, no deleting negatives)
Earlier single readings (before the three-reviewer rule): 2026-12-31 3/6; 2027-01-01 3/6.
- Round 0 (single reviewer, before the rule arrived; paper-v2 at 0b0d... "carry-over theory, strength figure, coupling, decisions
  demoted, appendix restructured"): **3/6** (soundness 3, presentation 2, contribution 2, confidence 4). Main points: (1) the target
  is the readout of the twin frame; against simulator state the prior has no advantage over constants; (2) worse than residual reuse
  on the published benchmarks; (3) model strength confounded with block length, predictors near-useless at short blocks; (4) the method
  is a system-level map to mostly one coefficient, +0.016 over block-length constants; (5) theory stresses coupling, evidence is model
  error; (6) unclear use case; (7) sealed test is in-distribution; (8) encoder robustness weak through the readout; (9) no pooled
  counterfactual predictor baseline. Stated route to 4: survive against the simulator-state target (or show the carried-over surprise
  is not mainly readout error) and on competent short-block predictors; say plainly the prior is a system-level alpha map that is
  worse on clean benchmarks.
Fixed reviewer prompt for all later rounds: the prompt of round 0, stored in reports/review_prompt.txt.

### Round 1 (2027-01-02, commit 86143ea, prompt `reports/review_prompt.txt` unchanged, three independent reviewers)

| reviewer | overall | soundness | presentation | contribution | confidence |
|---|---|---|---|---|---|
| R1-A | 3 | 3 | 2 | 2 | 4 |
| R1-B | 3 | 3 | 2 | 2 | 4 |
| R1-C | 3 | 3 | 2 | 2 | 4 |

**Median 3. Target (4) not reached.**

Points raised by all three:
1. The headline (readout coordinates) is partly readout-error correction; as physical increments the gain halves and learned beta only
   (0.713) is above the full prior (0.688). Physical increments should be the headline, on all 340 systems (44 are missing, 43 of
   them at 32 steps, the strongest models).
2. The learned per-query prior is not needed (system-level inputs only 0.597 vs 0.596; one coefficient within 0.005); margin over
   source constants 0.03. Present the method as a system-level calibration map.
3. The prior loses on the published benchmarks with competent models (beta* > 1 is outside the population); the abstention
   check is post hoc. Wanted: source systems with strong predictors and beta* > 1, a pre-fixed external test.
4. Theory is about disturbance coupling, which the experiments barely exercise (alpha* 0.78 -> 0.70 when all disturbance is redrawn).
5. Log-only baselines are weak or missing: readout-noise Wiener alpha, disagreement shrinkage, ART with N from the readout
   residuals. The claim "log-only rules do not reach residual reuse" is wrong as written (calibration slope 0.518 > 0.507).
6. Inconsistent numbers between runs (0.596/0.599/0.601/0.602), stale appendix wording, the 296 subset described three ways.

Plan for round 2 (no threshold changes, negative results stay): A117 log-only readout rules; physical increments for the
missing 44 systems if their features survive; extra comparators in physical increments (per-block constants, system-inputs-only,
disagreement shrinkage); reframe text around physical increments and the system-level map; correct the claims listed under (c)
and the inconsistencies under (d) of the three reports.

### Round 2 (2027-01-02, commit f9b57dd, same prompt, three new independent reviewers)

| reviewer | overall | soundness | presentation | contribution | confidence |
|---|---|---|---|---|---|
| R2-A | 3 | 3 | 2 | 2 | 4 |
| R2-B | 3 | 3 | 2 | 2 | 4 |
| R2-C | 3 | 3 | 2 | 2 | 4 |

**Median 3. Target (4) not reached.**

Changes since round 1: physical increments as the primary outcome on 338 development systems (A118), log-only rules (A117 and
disagreement shrinkage), pre-registered series P4 (100 new systems, Q1-Q6 all pass; PROTOCOL_PHYS.md), reframing, appendix
consistency pass. The reviewers acknowledge the protocol and the disclosure; the scores did not move.

Points raised by all three:
1. The only externally built, competent models (published benchmarks) contradict the method: below residual reuse on 9 of 11
   datasets. The stated reason (beta* > 1) is wrong; the error is an under-predicted alpha (0.56-0.75 against 0.93-0.99).
2. Competent models in the primary metric: thin and not favourable. P4, model alone >= 0.4 (16 systems): prior median 0.615 below
   residual reuse 0.638 (above on 12 of 16); the main text answered "No" to "only shrinkage for weak models?" without this number.
3. The method is not the best row in its own column: the eight-input system-level map and one-coefficient rules are level
   (P4: 0.684 vs 0.679 / 0.678 / 0.675). Wanted: the eight-input map as the method, ridge / one-feature baselines.
4. All robustness series (leave-one-value-out, sealed 120, encoders, ManiSkill, coupling, few-shot, strength figure) are in readout
   coordinates only.
5. Headline should be paired differences (+0.04, +0.03), not differences of medians; Q1 met its share threshold exactly.
6. Coupling barely exercised; disturbance share not measured; theory adds little.
7. Remaining inconsistencies: stale 296-system numbers in one appendix paragraph, margin over the disagreement rule quoted as
   0.03 / 0.04 / 0.027, input naming, "lost" vs "allocation ended".
Stated route to 4 (all three): pre-registered win in physical increments on competent models (>= 0.4 alone), no loss on the
published benchmarks after widening the sources, paper reframed around the eight-input map and paired effect sizes, robustness
series rescored in physical increments.

## Round 3 (2027-01-02, commit 5969878; three independent reviewers, same prompt `reports/review_prompt.txt`)

| Reviewer | Overall | Soundness | Presentation | Contribution | Confidence |
|---|---|---|---|---|---|
| R3-A | 3 | 3 | 2 | 2 | 4 |
| R3-B | 3 | 3 | 2 | 2 | 4 |
| R3-C | 3 | 3 | 2 | 2 | 4 |

**Median 3. Target (4) not reached.**

Changes since round 2: failed external BlueROV test and benchmarks in physical increments written into abstract, Section 5,
limitations and appendix; strength paragraph qualified with the unfavourable P4 subgroup; paired differences in the abstract.
The reviewers credit the disclosure; scores unchanged.

Points raised by all three:
1. The population is dominated by world models that have not learned the action effect (model alone 0.025, below zero on 131
   systems, checkpoints at step 800 of 20,000, 400 episodes against 8k-131k in the benchmark recipe). On competent models the
   method loses: benchmarks 9 of 11, BlueROV failed, P4 model >= 0.4 subgroup 0.615 vs 0.638.
2. Margin +0.03 over source constants; the eight-input system-level map, beta alone and (P4) alpha alone are level. Wanted: the
   system-level map as the method; ridge/linear on the eight inputs; a one-feature map (factual held-out R2 or log H).
3. Transfer series (leave-one-value-out, sealed 120, encoders, ManiSkill, coupling) only in readout coordinates.
4. "Most of the surprise is model error" is not measured (App. says the disturbance share was not measured); coupling varied
   only for per-step noise on 20 systems.
5. ART with N=0 is handicapped; "logs support none of alpha" too strong. No decision benefit. Theory thin.
6. Title "Across Systems" not supported (cross-kind test fails). Q1 met exactly at threshold: say so in the abstract.
7. Inconsistencies: appendix intro "Their fourth simulator is not included"; tab:runs omits BlueROV; beta* 1.16-1.27 vs 1.26 vs
   1.28; "9 of 10" vs "nine datasets"; "18 among 80 long-block systems" not traceable in the appendix; "150 ... 128" not
   derivable; state-model prior 0.772/0.78/0.75; few-shot 0.59 vs 0.585; abstract 340 vs 338; input naming; H=32 50 vs 48.
Stated route to 4 (all three): a pre-registered demonstration on competent models (published-simulator kind, model alone >= 0.4)
that the system-level map beats residual reuse, source constants and trivial one-feature/linear baselines, leave-one-simulator-
out; paper rescoped to the system-level map and to what survives.
