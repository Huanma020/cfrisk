# Sealed test for image world models (binding from tag img-protocol-1)

Status 2026-12-30: the user adopted the criteria I1-I6 below as proposed ("采用"). This file, data/make_systems_img_s3.py,
scripts/img_score.py and scripts/aux/sysimg_spec_node.sh are tagged img-protocol-1 before any sealed system is specified or simulated.

## Why
The paper's main experiment is now the image population (CWM predictors on frozen DINOv2-S features). All of its results
are development results; the only sealed test (PROTOCOL_POP.md, tags pop-protocol-1/1a/1b) used state models. A reviewer
can therefore discount every image number as tuned. This series gives the image results one test on systems that did not
exist when the method, the criteria and the scoring script were fixed.

## Frozen method (trained on development systems only)
- Development systems: the 340 image systems of data/systems_img.json (img0000-img0339), dumps as produced by
  scripts/sysimg_ab.py with the default recipe (history 1, width 1024, three seeds).
- TwinPrior: learner, twelve query inputs, clipping to [0, 1.5] exactly as in scripts/sysimg_main.py, with the system-level
  context of A96 (SYSCTX=1: medians of the six scale inputs over a system's queries, per family). The version without the
  context is scored too and reported, without a threshold.
- Unseen tasks: the five task folds of the development analysis are reused. A sealed system of task T is scored with the
  models trained on the development systems of the four folds that do not contain T. No sealed system is ever a source.
- Comparators, same folds: residual reuse, model prediction, two source constants, learned beta only, learned alpha only,
  ART (scripts/sys_art.py), best constants on the target's own twins (reference).
- Gain level: gain head as in scripts/sysimg_gain.py (cost = distance to the final state of the episode).
- Primary space: readout coordinates (`physd`). Feature space is secondary.

## Sealed systems (to be generated after the tag; random seed 20270105, simulator seeds 7000+i)
S3: 120 Meta-World image systems, tasks cycled over the 50 tasks.
- i < 60 "same values": behaviour, disturbance, strength as in data/make_systems.py; H drawn uniformly from {1, 4, 8, 16, 32}.
- i >= 60 "new values": H drawn from {2, 12, 24}; disturbance strength in {0.2, 0.45} (0 if none); behaviour and
  disturbance type as before.
Everything else as for the development systems (400 episodes of 120 steps, 2,000 queries, four families, 224x224 frames,
observation noise 0). A system counts if its replay check is exact (replay_maxdiff = 0); failed systems are reported.

## Criteria (adopted; development values in brackets are for unseen tasks on the 340 systems, results/sysimg_main340c.jsonl)
- I1 Readout coordinates, all 120: median over systems of (TwinPrior - residual reuse) >= +0.03, and TwinPrior above
  residual reuse on >= 85 % of systems. [dev: +0.081; 330/340 = 97 %]
- I2 Readout coordinates, all 120: TwinPrior above two source constants on >= 70 % of systems, and the 95 % task-clustered
  interval of the median difference excludes zero. [dev: 307/340 = 90 %; +0.031, interval +0.025 to +0.037]
- I3 Readout coordinates, the 60 "new values" systems: TwinPrior above residual reuse on >= 80 % and median difference
  >= +0.02. [dev, leave-one-block-length-out: 315/340 = 93 %; +0.073]
- I4 Feature space, all 120: TwinPrior above residual reuse on >= 95 % and above two source constants on >= 85 %.
  [dev: 340/340; 339/340]
- I5 Gap closed: median over systems of (TwinPrior - reuse) / (best constants - reuse), systems with a denominator
  above 0.01, >= 60 %. [dev: 93 %]
- I6 Gain head: share of the oracle's gain realised by action selection above that of residual reuse on >= 65 % of
  systems. [dev: 92 % of 340 systems; share 0.20 against 0.10]
Reported without thresholds: learned alpha only, learned beta only, ART, TwinPrior without system context, the state-model
(MLP) version on the same sealed episodes, mean-gain error ratio, results by block length.

## Rules
- The protocol, the specification script, the scoring script (rehearsed on development data: sealed mode must reproduce
  the development numbers when pointed at development systems) and the criteria are committed and tagged before any sealed
  system is simulated.
- One scoring run. No threshold, input, learner setting or system list changes after the tag. A failed criterion is
  reported as failed.
- Deviations forced by errors are written into this file as amendments with a new tag before the scoring.

## Cost
About 4 hours on three nodes (collection is CPU-bound; 120 systems x 3 predictor seeds).

## Rehearsal (2026-12-30, development systems only; results/img_rehearse.jsonl)
scripts/img_score.py MODE=rehearse: pseudo-sealed = the 170 development systems with an odd index, sources = even-index
development systems outside the target's task fold (122 to 149 per fold, less than half of what the sealed run will use),
pseudo "new values" = the 50 pseudo-sealed systems with H in {16, 32}. Values: I1 +0.086 and 96 %; I2 88 %, interval
[+0.020, +0.037]; I3 +0.083 and 86 %; I4 100 % and 100 %; I5 92 %; I6 94 %. These are development numbers; they only show
that the script runs and agrees with scripts/sysimg_main.py. Specification script: data/make_systems_img_s3.py (run only after the tag).

## Execution
Generation: scripts/aux/sysimg_spec_node.sh with IMGFILE=data/systems_img_s3.json (tested end to end on two development
systems before the tag; outputs deleted). Scoring: MODE=sealed CFRISK_IMG_SEALED=1 scripts/img_score.py, once, with the
development dumps as sources and the sealed dumps as targets.

## Outcome (2026-12-30, scored once; results/img_score.jsonl, log logs/sysimg/img_score_sealed.log)
Generation: 120 systems on rn05 and rn04 (60 each), 0 failures, replay_maxdiff = 0 on all 120. Scoring on rn03 with the
development base /scratch/hmn2q_cfrisk/sysimg240 and the sealed base /scratch/hmn2q_cfrisk/s3; sources per fold 269-275.
- I1 PASS: median difference +0.066 (interval [+0.052, +0.076]); above residual reuse on 113/120 = 94 %.
- I2 PASS: above two source constants on 105/120 = 88 %; median difference +0.037, interval [+0.025, +0.052].
- I3 PASS: new values: above residual reuse on 55/60 = 92 %; median difference +0.064.
- I4 PASS: feature space: above residual reuse 120/120, above constants 120/120.
- I5 PASS: median gap closed 88 % (119 systems with a denominator above 0.01).
- I6 PASS: gain-head selection above residual reuse on 117/120 = 98 % (share 0.098 -> 0.219).
Without thresholds (readout medians): model 0.175, residual reuse 0.519, constants 0.526, beta only 0.553, alpha only 0.576,
TwinPrior 0.584, best constants 0.604, ART 0.502 (above reuse on 25). TwinPrior above beta only on 99, above alpha only on 76
(+0.004 [+0.002, +0.005]). Without system context 0.583 (above reuse 111, above constants 94; context higher on 83).
Feature space: 0.153 / 0.308 / 0.384. State MLPs on the same episodes: reuse 0.533, constants 0.227, beta only 0.654,
TwinPrior 0.676 (above reuse 109, above beta only 70), best 0.724. Gain head: RMSE 0.885 vs 0.949, mean-gain ratio 0.62.
Seven systems below residual reuse (all H >= 12; five with expert data).
Deviations: none in method, criteria or systems. The scoring record has git_dirty = true because the generation appended run
records to two tracked files (results/sysimg_ab.jsonl, results/sysimg_collect.jsonl); code and protocol equal the tag
(git diff img-protocol-1 on the scoring code: empty). The scoring must not be rerun and results/img_score.jsonl not deleted.
