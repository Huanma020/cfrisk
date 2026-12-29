# Sealed series for the population results: BINDING under the tag `pop-protocol-1`

Status: draft written 2026-12-28 by the rn00 session. On 2026-12-28 the user adopted the thresholds below unchanged
("直接采用"). This file, the frozen method, the sealed system specifications (data/systems_pop_s1.json,
data/systems_pop_s2.json, written by data/make_systems_pop.py) and the scoring script (scripts/pop_score.py) are committed
under the tag `pop-protocol-1`. Before the tag nothing was generated for the sealed systems (no simulator data, no model).
After the tag: generate, one scoring run (`MODE=sealed CFRISK_POP_SEALED=1 scripts/pop_score.py`, which refuses to run
twice), everything reported, no threshold changed, no method change.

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

## Criteria (agreed 2026-12-28; development values in brackets)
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

## Points settled before the tag
1. Thresholds: adopted by the user as drafted (2026-12-28).
2. P1 and P6 "median R2 of TwinPrior minus residual reuse" = difference of the two medians (as in the paper's tables); the
   median of per-system differences is reported next to it without a threshold.
3. P2 gap closed = (median TwinPrior - median residual reuse) / (median best constants - median residual reuse) on S1.
4. P3 "above the two global constants": constants fitted on the sources as in scripts/sys_xeng.py.
5. P5 "action selection above residual reuse": per system, the share of the best attainable gain captured by the action the gain head chooses is
   above that of residual reuse (ties count as not above), computed by the evaluation code of scripts/sys_gain3.py.
6. S2 experts: the seven released ManiSkill experts are in ~/cfrisk_data/rn00/maniskill (home copy), so S2 is collected on
   rn05. S2 keeps the seven development tasks with new seeds; the paper must say so.
7. S3 (image systems) is not part of this series.
8. Systems: S1 ids pa0000-pa0119 (simulator seeds 5000+i; pa0000-0059 "same", pa0060-0119 "new"), S2 ids pb0000-pb0027
   (seeds 5200+i). Pipeline per system: data/collect_sys.py or data/collect_sysms.py (unchanged apart from path
   overrides by environment variable), then scripts/sys_ab.py (unchanged apart from the three-member setting "e3").
   A system enters the scoring only if its replay check is exact (replay_maxdiff = 0); the scoring refuses to run unless all
   148 systems are present. If a system cannot be generated (simulator failure), it is regenerated with the same
   specification; no specification is changed or dropped after the tag.
9. Rehearsal (scripts/pop_score.py MODE=rehearse, development systems only: pseudo-S1 = one task fold of 45 systems,
   pseudo "new values" = its 12 systems with H = 8, pseudo-S2 = the 63 development ManiSkill systems): P1 +0.180 / 84%,
   P2 78%, P3 60% / 82%, P4 98%, P5 93% / 0.67 / 82%, P6 +0.031 / 75% (fails its 0.05 threshold on this pseudo-set),
   P7 75%. These are development numbers and only check the mechanics; the P6 threshold is not changed.
10. Cost: about 148 collections on CPUs (rn05 job 19849) and about one GPU-minute per system for scripts/sys_ab.py.

## Amendment 1 (2026-12-28, after the tag `pop-protocol-1`, before any S2 data existed; tag `pop-protocol-1a`)
The S2 simulator seeds 5200+i cannot be used: data/collect_sysms.py resets the simulator with 10^6 (seed + 1) + episode,
which exceeds 2^32 for seeds above 4293, and all 28 collections stopped at start-up (16 with this error; 12 because three
expert files were missing on the rn05 local disk, restored from the home copy, byte-identical files). No S2 file was
written and nothing about a sealed system had been computed (S1: raw simulator data only, no model). Change: S2 seeds are
4200+i instead of 5200+i (development ManiSkill seeds are 1000-1062, so still no shared seed). Every other field of the 28
specifications, all 120 S1 specifications, the method, the scoring script and the thresholds are unchanged. The collector
code is not changed. This deviation is reported in the paper's account of the sealed series.

## Amendment 2 (2026-12-28, after the tags `pop-protocol-1`/`-1a`, before the scoring; tag `pop-protocol-1b`)
At the user's request two comparisons are added to the one scoring run. They answer review points W1 and W3. They were
added after the tag and before any scoring: at this point the sealed raw data of S1 and the per-system world-model fits of
S1 existed (S2 was still being collected), and no method, baseline or metric had been computed on any sealed system.
- "beta only": alpha fixed to 1, beta(x) learned on the sources (same rows and trees as the mean model; identical to
  a1_blearn of scripts/sys_w1.py, A90), and as an upper reference the best beta per family with alpha = 1.
- ART (adaptive residual transport, A91): scripts/sys_art.py per target system, default k = 128, selected candidate, and the
  best of its three candidates as an upper reference. It uses no source systems.
Reported for S1, the 60 "new values" systems and S2: medians, number of systems where TwinPrior is above each, differences.
No threshold is attached; the outcome is reported as it is and cannot change the verdict of P1-P7. The thresholds, the
frozen method, the system specifications and the existing tags are unchanged; the code computing P1-P7 is unchanged
(rehearsal on development systems: criteria, report and per-system values identical to the rehearsal under the first tag;
the two added columns reproduce results/sys_w1.jsonl and results/sys_art.jsonl exactly on the rehearsal systems).
The scoring is still run once, with these comparisons inside it.
