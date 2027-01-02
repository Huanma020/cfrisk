# Pre-registered series P4: physical increments (binding from tag phys-protocol-1)

Written 2027-01-02 after review round 1 (three reviewers, 3/3/3). The thresholds below are mine (Claude), chosen from development
values only; the user has not reviewed them. They are committed and tagged before any P4 system is specified on disk or simulated.

## Why
All three reviewers say the readout-coordinate headline is partly a correction of readout error, and that no result in physical
increments has criteria fixed beforehand or covers all block lengths. The earlier sealed series (PROTOCOL_IMG.md) was scored in
readout coordinates and is not touched or re-analysed here.

## Outcome definition
Physical increments as in ASSUMPTIONS A116: the model's predicted change is readout(predicted frame) - readout(starting frame);
the logged and the twin outcome are true changes of the simulator state. Surprise r = true logged change - predicted change;
target t likewise for the twin; predicted effect unchanged. Standardised by the logged increments as everywhere.

## Frozen method (trained on development systems only)
- Development systems: the image systems of data/systems_img.json for which physical-increment dumps exist when P4 is scored
  (the 296 of A116 plus the refits of A118; at most 340 minus the two with float16 overflow). The number is recorded in the result.
- TwinPrior exactly as in scripts/sysimg_main.py with SYSCTX=1 (twelve query inputs + six system-level medians, both coefficients,
  clipping to [0, 1.5]), fitted on the development dumps in physical increments. No setting is changed.
- Unseen tasks: the five development task folds (tasks permuted with seed 0, as scripts/sysimg_clean_inc.py). A P4 system of task T
  is scored with the models trained on the development systems of the four folds without T. No P4 system is ever a source.
- Comparators, same folds: model prediction; residual reuse; log-only disagreement rule (alpha = 1, beta = clip(1 - (e_c/|c|)^2, 0, 1)
  per query, no twins); two source constants; source constants fitted on the source systems with the target's block length;
  the same trees with the eight system-level inputs only; learned alpha only; learned beta only; best constants on the target's own
  twins (reference).
- Script: scripts/phys_score.py (MODE=sealed CFRISK_PHYS_SEALED=1; refuses to run twice; writes results/phys_score.jsonl).
  Rehearsed on the 80 long-block systems of A114, which are development data by now (results/phys_rehearse.jsonl).

## Systems (generated after the tag; data/make_systems_img_p4.py, random seed 20270110, simulator seeds 9000+i)
100 Meta-World image systems, the 50 tasks twice, block lengths 1, 4, 8, 16, 32 with 20 systems each, behaviour data, disturbance
type and strength drawn as for the development systems. Everything else as for the development systems (400 episodes of 120
steps, 2,000 queries, four families, unchanged published predictor recipe, three seeds, readout). A system counts if its replay
check is exact and its dumps are finite; systems left out are reported with the reason.

## Criteria (physical increments; development values in brackets: 296 systems, unseen tasks, results/inc_simple.json)
- Q1 All systems: median over systems of (TwinPrior - residual reuse) >= +0.02 and TwinPrior above residual reuse on >= 75 %.
  [dev +0.038; 251/296 = 85 %]
- Q2 TwinPrior above two source constants on >= 65 % of systems and the 95 % task-clustered interval of the median difference
  excludes zero. [dev 235/296 = 79 %; +0.028]
- Q3 TwinPrior above the source constants of the target's block length on >= 60 % and the interval excludes zero.
  [dev 231/296 = 78 %; +0.025]
- Q4 TwinPrior above the log-only disagreement rule on >= 65 % and the interval excludes zero. [dev 241/296 = 81 %; +0.034]
- Q5 Long blocks (8, 16, 32 steps; 60 systems): TwinPrior above residual reuse on >= 70 % and median difference >= +0.02.
  [dev 106/128 = 83 %; H=8 +0.082 (0.514 -> 0.596), H=16 0.470 -> 0.555, H=32 0.372 -> 0.442]
- Q6 Two coefficients: TwinPrior above learned beta only on >= 60 % of the systems with 16 or 32 steps, and above learned alpha only
  on >= 60 % of the systems with 1 or 4 steps. [dev 42/56 = 75 %; 130/168 = 77 %]
Reported without thresholds: system-level inputs only, learned alpha only and beta only on all systems, readout coordinates,
results by block length and for systems whose model alone explains at least 0.4.
Known from development and expected here too, stated in advance: learned beta only has the higher median over all systems
(0.710 against 0.683), because it is better on one-step and four-step blocks; the system-level-inputs-only version is level with the
full prior (0.694 against 0.683).

## Rules
One scoring run. No threshold, input, learner setting or system list changes after the tag. A failed criterion is reported as
failed, in the paper too. Deviations forced by errors are written into this file as amendments with a new tag before the scoring.

## Result (2027-01-02, one scoring run, `results/phys_score.jsonl`, log `logs/phys_score.log`)
100 systems, none left out (replay exact on all 100, dumps finite). Development base: 338 systems. No amendment was needed.
Physical increments, medians: model 0.085, residual reuse 0.641, disagreement rule 0.643, two source constants 0.599, constants per
block length 0.614, system-level inputs only 0.679, learned alpha only 0.678, learned beta only 0.675, TwinPrior 0.684, best
constants 0.708.
- Q1 PASS: median difference to residual reuse +0.032 [0.017, 0.048]; above on 75/100 (threshold 75 %, met exactly).
- Q2 PASS: above two source constants on 80/100; +0.034 [0.023, 0.045].
- Q3 PASS: above constants per block length on 77/100; +0.031 [0.015, 0.047].
- Q4 PASS: above the log-only disagreement rule on 78/100; +0.027 [0.014, 0.041].
- Q5 PASS: blocks of 8, 16, 32 steps: above residual reuse on 46/60; median +0.035.
- Q6 PASS: above learned beta only on 31/40 systems with 16 or 32 steps; above learned alpha only on 29/40 with 1 or 4 steps.
Without thresholds: TwinPrior above system-level inputs only on 55, above alpha only on 67, above beta only on 53 (all systems).
By block length (1, 4, 8, 16, 32), residual reuse / TwinPrior: 0.896/0.951 (17/20), 0.805/0.815 (12/20), 0.524/0.607 (15/20),
0.464/0.507 (16/20), 0.443/0.552 (15/20). Learned beta only: 0.971, 0.830, 0.601, 0.516, 0.492 (prior above on 0, 9, 13, 14, 17).
Systems whose model alone explains >= 0.4 (16): residual reuse 0.638, TwinPrior 0.615 in median, TwinPrior above on 12 of 16.
Readout coordinates: residual reuse 0.546, TwinPrior 0.607 (above on 90), two constants 0.565 (88), per block 0.596 (73).
