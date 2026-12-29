# Review received 2026-12-28 (score 3) and plan per point

Passed on by the user through another session at 12:35 CST with the words: "这是给metacfr-s的review，让他跑完实验看一下这些问题怎么改".
The review was written against the paper before the A88/A86 updates. Summary of its points (full text: transcript of the
rn00 session / the user's chat) and what to do. Status as of 15:25 CST, rn00 session.

## W1 Missing simple baseline (alpha = 1, learn beta only; fixed shrinkage) : EXPERIMENT DONE (A90); paper has a paragraph "One coefficient or two" (Section 5.5) + abstract sentence; a table with all rows is still to add
Result: the reviewer is right on Meta-World ((1, beta(x)) 0.774 vs full 0.772), but on ManiSkill the roles swap: alpha = 1 stops
at 0.549 even with the oracle beta, (alpha(x), 1) 0.607, full 0.628. To do in the paper:
- add a table "one coefficient or two" with the rows (1,0), (1,0.25), (1,0.5), (1, beta(x)), (alpha(x),1), full, for both
  populations (numbers in ASSUMPTIONS A90); put it in Section 5.1 or 5.5 and move something to the appendix for space;
- reposition: the contribution is not "alpha must be learned everywhere" but "which coefficient matters depends on the system
  and cannot be read from its logs; a cross-system prior over both is right in both populations";
- abstract/intro: say that on Meta-World the gain comes from beta.
## W2 Rigor of the propositions : TEXT, not done
- Prop. 1: write the assumptions into the statement (behaviour policy independent of the disturbance given z; exact model on
  logged actions; finite second moments); add the remark that with model error alpha* also absorbs model error.
- Prop. 2: either include the term (1/2) E[d' H d] with d = beta c - delta, or state the order assumption under which it is
  dropped (d = O(sigma^2)); restrict the statement to alpha in [0,1] (for alpha > 1, (1 - alpha^2) Sigma is not a covariance)
  and say that the method's clip at 1.5 is outside the proposition.
- Prop. 3: call it an idealised random-effects analysis of sample complexity; say it does not cover boosted trees or the
  alternating fit.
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
## W4 All 240 systems are development results; task-clustered intervals : PARTLY
- sealed series: PROTOCOL_POP_DRAFT.md (thresholds need the user's agreement);
- task-clustered bootstrap: implemented in scripts/sys_w1.py (2000 resamples over the 50 tasks): full - residual reuse
  +0.197, 95% CI [+0.151, +0.249]; add these intervals to Section 5.2 and Figure fig_lso.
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
