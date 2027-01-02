# Pseudo-twin route, step 2: checks on existing data (no training) — 2a FAILS, stopped before step 3

Branch `pseudotwin`, 2027-01-01. Main is untouched (dcfb118). Nothing was trained. Twins were used only for scoring.
Scripts: `pt/scripts/check2a.py`, `check2a_report.py`, `check2b.py`. Results: `pt/results/check2a.jsonl` (one line per
system), `check2a_summary.txt` (all tables), `check2b.json`.

## 2a. Do near-state, different-action pairs in the logs carry the action effect?

Design. 340 development image systems (97 expert-like `low`, 78 `mixed`, 75 `high`, 90 `rand`). Pool: logged transitions
of the training episodes (about 36,000 per system). Queries: the 2,000 twin events x 4 alternative-action families.
States are matched on the frozen DINOv2-S features only; an oracle matching on the simulator state is reported as the
ceiling of pairing. Outcome: H-step increment of the simulator coordinates in sd units; true effect = exact twin outcome
minus logged outcome; the model's effect is `c` of the stored predictor (296 systems with three seeds; same dumps as the paper).
Score: per-system correlation of the estimated with the true effect over queries and coordinates.
The decision rule was written in the script before the run: pass if the nearest-pair estimate or the local linear
estimate (K = 50 nearest logged states) has a higher median correlation than the model on the expert-like systems and is
higher on more than half of them.

How many pairs exist. "Near" = feature distance below the median distance between consecutive frames of an episode;
"different action" = rms distance above 0.3 sd; partner from another episode.

| behaviour | logged transitions with a near state | with a near state and a different action | action distance to near states / to any state |
|---|---|---|---|
| expert-like | 42% | 39% | 0.56 / 1.33 sd |
| mixed | 33% | 31% | 0.68 / 1.35 |
| high noise | 20% | 20% | 1.08 / 1.40 |
| random | 9% | 9% | 1.32 / 1.40 |

The median transition has no such partner in any behaviour class. In expert-like logs the near states exist but their
actions are close to the logged one (0.56 sd against 1.33 sd between arbitrary transitions).

Correlation with the true effect, four families pooled: median over systems (systems above the model).

| estimate | expert-like (97) | mixed (78) | high (75) | random (90) |
|---|---|---|---|---|
| model's predicted effect | 0.332 | 0.486 | 0.435 | 0.615 |
| nearest pair, K = 50 | 0.137 (19) | 0.260 (12) | 0.286 (18) | 0.396 (7) |
| local linear, K = 50 | 0.149 (22) | 0.333 (16) | 0.379 (35) | 0.451 (18) |
| local linear, K = 200 | 0.243 (35) | 0.466 (38) | 0.565 (52) | 0.644 (54) |
| nearest pair, oracle state matching, K = 50 | 0.114 (18) | 0.229 (12) | 0.277 (17) | 0.366 (8) |
| local linear, oracle state matching, K = 50 | 0.130 (18) | 0.320 (16) | 0.386 (33) | 0.433 (20) |
| linear in the action, all logs, no state matching | 0.506 (77) | 0.601 (64) | 0.624 (64) | 0.702 (65) |

Decision rule: nearest pair 0.137 against 0.332, above the model on 19/97; local linear 0.149, above on 22/97. **2a fails.**

Reading.
1. Pairing loses in every behaviour class, in every family (including `support`, the resampled in-policy action) and at
   every block length; it is worst exactly on the expert-like logs it was meant for.
2. The feature metric is not the cause: matching on the true simulator state gives the same numbers. The cause is the
   variance of a difference of two logged outcomes whose actions differ little, against an effect that is small.
3. The estimates improve monotonically as the neighbourhood grows (K 10 -> 50 -> 200), and the limit, one linear map from
   action to increment fitted on all logs with no state at all, beats the model on 270/340 systems (median +0.128 in
   correlation; 77/77 systems at H = 1). So the information about the action effect in these logs is global and close
   to linear; local state-conditioned comparison throws it away.
4. Caveats on point 3. (i) The linear map regresses simulator-state increments directly, while the model predicts features
   that pass through a readout; the comparison favours the linear map. (ii) Its effect R2 on expert-like systems is still
   negative (median -1.13; model -0.57): correlation is higher but the size is over-estimated. (iii) Meta-World actions are
   end-effector displacements, so a near-linear state-independent effect is a property of this benchmark. It is an
   observation, not a method; an additive linear action term is an old idea and would not carry a method paper by itself.

## 2b. Within one behaviour class and one block length, does a higher log R2 go with worse action effects?

296 systems with stored predictors, readout coordinates. Between behaviour classes the earlier table holds: expert-like
factual R2 0.54 with effect correlation 0.33 and effect R2 -0.36; random 0.21 with 0.45 and +0.18.

Inside the 16 (behaviour, H) cells with at least 5 systems, rank correlation of the factual held-out R2 with
- the effect correlation: +0.57 [+0.48, +0.65] pooled, negative in 1 of 16 cells;
- the effect R2: +0.21 [+0.08, +0.33], negative in 4 of 16;
- the model-alone counterfactual R2: +0.10 [-0.03, +0.22], negative in 6 of 16.

The inverse relation appears only in short blocks with expert-like or mixed data: expert-like H = 1 (-0.75 effect R2, -0.81
counterfactual R2, n = 24), expert-like H = 4 (-0.51, -0.59, n = 32), mixed H = 1 (-0.43, -0.49, n = 14). Everywhere else
better log fit goes with better effects (for example random H = 16: +0.95). **The claim "the better the log fit, the
worse the action effect" does not hold within cells in general**; it is a between-behaviour effect plus a short-block
effect in expert-like data.

## Consequence
Step 3 (40 systems on rn03) was not started and no thresholds were committed, as instructed for a failed 2a.
The narrow route "pair nearby states from existing logs" has no signal above the existing model in these data.
