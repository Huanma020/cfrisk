# Sealed series for the population results: DRAFT, not binding

Status: draft written 2026-12-28 by the rn00 session. It becomes binding only when (i) the user has agreed to the
thresholds and (ii) the method, this file (renamed PROTOCOL_POP.md) and the scoring script are committed under the tag
`pop-protocol-1`. Until then nothing below may be generated beyond raw simulator data, and no model, feature, coefficient
or metric may be computed on the sealed systems. After the tag: one scoring run, everything reported, no threshold changed.

## Why
All population results (A77-A88) are development results: 240 Meta-World systems and 63 ManiSkill systems on which the
inputs, the coverage context (A80), the predictive spread (A81) and the gain head (A88) were chosen. The paper needs one
set of systems generated after the method is frozen (design note of 2026-12-28, stage 3).

## Frozen method (trained once, on development systems only)
- TwinPrior mean model: scripts/sys_gain.py `fit_mean` (12 inputs, alternating weighted least squares, clip [0, 1.5]).
- Predictive spread and gain head: scripts/sys_gain3.py `fit2`.
- With target twins: scripts/sys_fewshot.py, shrinkage K1 = 3.
- Controls: alpha fixed to 0; surprise permuted (scripts/sys_eval.py).
- Baselines: model prediction, residual reuse, their average, two global constants fitted on the sources, factual
  calibration slope (scripts/sys_factual.py), best constants per family with target twins (upper reference).
Sources: variant M = the 240 Meta-World systems; variant M+S = plus the 63 ManiSkill systems. M is primary.

## Sealed systems (generated after the tag, new random seed 20270103, simulator seeds 5000+i)
- S1, Meta-World, 120 systems, tasks cycled over the 50 tasks. 60 "same values": axes drawn as in data/make_systems.py.
  60 "new values": disturbance strength in {0.2, 0.45}, observation noise 0.15, block length in {2, 6}, world model "e3"
  (three members; never used in the population) or default; behaviour drawn as before.
- S2, ManiSkill, 28 systems: the seven tasks, new seeds, axes as in data/make_systems_ms.py. Sources M only, so the engine
  is unseen by the prior. (New ManiSkill tasks would be better; only seven released experts are on disk. To check.)
- S3 (optional, only if ready before the tag): image-latent systems from the CWM pipeline, reported separately.
No sealed system shares a simulator seed with a development system. Tasks are not new in S1 (all 50 are in the population);
the paper must say so, and the unseen-task evidence stays the development five-fold result.

## Criteria (proposed; development values in brackets; the user decides the thresholds)
Pooled state R2 over the four query families, per system; medians over systems.
- P1 (state level, S1): median R2 of TwinPrior minus residual reuse >= 0.10, and TwinPrior above residual reuse on >= 75%
  of systems. [dev, unseen tasks: +0.21, 222/240 = 92%]
- P2 (gap closed, S1): TwinPrior closes >= 60% of the median gap between residual reuse and best constants. [dev ~90%]
- P3 (not explained by simpler rules, S1): TwinPrior above the two global constants on >= 60% of systems [dev 71%] and above
  the factual calibration slope on >= 70% [dev 90%].
- P4 (the surprise is used, S1): full model above both controls on >= 80% of systems.
- P5 (gains, S1): gain head below residual reuse in per-query RMSE on >= 80% of systems [dev 94%], median mean-gain error
  ratio <= 0.90 [dev 0.78], action selection above residual reuse on >= 65% of systems [dev 76%].
- P6 (new values, the 60 "new values" systems alone): P1 with thresholds 0.05 and 65%.
- P7 (other engine, S2, sources M): TwinPrior above residual reuse on >= 65% of systems. [dev early look, 29 systems: 76%]
Reported without a threshold: every number per axis value, block lengths 2 and 6 for the gain head (development failed at
1 and 8), rank correlation and harm AUROC, target twins k = 0, 10, 30, 100, the M+S variant.
Wording rule: the main claim (cross-system prior for the two coefficients) is written as confirmed only if P1-P4 hold;
the decision claim only if P5 holds; each failed criterion is stated in the abstract or the limitations.

## Open points before the tag
1. Thresholds above: need the user's agreement (they were set by me below the development values).
2. Cost of generating S1 + S2: 240 development systems took the CPUs of rn04/rn05 for several hours; rn05 ends Jan 3.
   ManiSkill experts are only on rn04 (ends Jan 1 06:08): S2 raw data must be collected before that, or the experts copied.
3. The scoring script (scripts/pop_score.py) is not written yet; it must be rehearsed on development systems only.
