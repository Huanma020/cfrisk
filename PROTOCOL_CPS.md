# Counterfactual prediction sets: one-day keep/drop check (written and committed before any run)

2027-01-02, branch `paper-v2`. Requested by the user. Development data only (340 image systems, readout coordinates,
existing dumps); no world model is trained; sealed data are not touched. Script: `scripts/cps_check.py`, run once.
If a bug forces a rerun, the bug and the rerun are recorded here. Thresholds below are not changed after the run.

## Method under test
For a query of a target system, the TwinPrior prediction `alpha(x) r + beta(x) c` gets a 90% prediction set: a ball
around it whose radius depends on the system's log statistics and is calibrated on twins of source systems.
- Score of a query: e = ||t - alpha r - beta c|| / sqrt(D) (standardised increments, D active coordinates).
- Five task folds (50 tasks, permutation with seed 0). For target fold k the four other folds are the sources; no system of
  a target task is used for the centre, the width or the calibration.
- Centre: TwinPrior fitted on all source systems (same learner, inputs and clipping as the paper; 18 log-only inputs).
- Cross-fitted source residuals: for each source fold j, TwinPrior fitted on the other three source folds gives the scores
  of the systems of fold j.
- Width: boosted trees (the paper's settings) regress log e on the 18 log-only inputs; for each source fold j the width
  model h_j is fitted on the cross-fitted scores of the other three source folds and normalises the scores of fold j.
- Calibration grouped by task: q = 0.9 quantile of the normalised scores e / exp(h_j) of the source systems, every source
  task with equal total weight. Radius for a target query: q * exp(mean_j h_j(x)).
- Gain version for (d): gain g = c(y_obs) - c(Y(a')), c = distance to the episode's final state (as in the paper), divided
  by s, the standard deviation of the residual-reuse gain over the system's queries (factual). Point estimate g_hat = gain
  of the TwinPrior prediction. One-sided score (g_hat - g) / exp(w_j(x)) with a width model w_j for log |g_hat - g| fitted
  and calibrated exactly as above; lower bound L = g_hat - q_g * exp(mean_j w_j(x)), q_g the 0.9 quantile.

## Comparators
- Log-only set (b): centre = the model's own prediction mu(z, a'); radius = 0.9 quantile of ||r|| / sqrt(D) over the
  target's own held-out logged transitions (split conformal on factual residuals). Reported as well with the TwinPrior centre.
- Constant-width set (c): centre = residual reuse; one radius for all systems = task-weighted 0.9 quantile of the
  residual-reuse error over the source systems.

## Criteria (all four must hold for the method to go into the paper; otherwise it is dropped and recorded as such)
a) On unseen tasks the mean over the 340 systems of the per-system coverage is at least 0.88, and at least 85% of the
   systems have a coverage of at least 0.80.
b) The log-only set has a mean coverage below 0.80 (otherwise twins are not needed).
c) The median over systems of the system's median radius is at least 15% smaller than the median over systems of the
   constant-width radius.
d) Adopting a' when L > 0 instead of when g_hat > 0: the share of adoptions with g < 0 falls by at least one third, and
   the realised gain (mean over all query-alternative pairs of g/s over adopted pairs, zero otherwise) is at least half
   of that of the point rule. Pooled over all systems, equal weight per system.

## Reported without thresholds
Coverage by behaviour, block length and disturbance; coverage and radius of the constant-width set; the triangle-inequality
lower bound from the state-level set in the cost's norm; the same sets at 80%.

## Novelty boundary (from the user's search)
Group-conditional coverage on new groups (2306.06342), intervals for a fixed world model under policy shift on one system
(2610.35877) and per-action prediction sets for decisions (2607.02206) exist. What would be new here is only: the width is
decided by log statistics of the target system, and the calibration uses twins of other systems. 2605.05051 (no finite
valid interval for individual effects from observational data without structure) is cited only after its conditions are checked.

## Literature check (2027-01-02, abstract and HTML pages read by a fetch agent; the HTML of 2605.05051 was read only in part)
- 2605.05051 (Tao, Zhou, Yang): estimand is the individual treatment effect Y(1) - Y(0) with a binary treatment, under strong
  ignorability and overlap, real-valued outcomes; any set with marginal coverage uniformly over that class has infinite
  expected length, because the coupling of the two potential outcomes is free. It applies to our setting only as motivation:
  our action is continuous, outcomes are physically bounded (with bounded outcomes a finite trivial set exists), and the
  statement is uniform over a class, not about one known law. Cite with these caveats, not as a theorem about our problem.
- 2306.06342 (Lee, Barber, Willett): distribution-free inference with hierarchical data (repeated measurements per group).
- 2610.35877 (Mittal, Gupta): weighted conformal calibration of a fixed world model under a change of policy; one robot system.
- 2607.02206 (Zheng, Jin): prediction sets for counterfactual decisions with policy-coupled coverage.

## Result (2027-01-02, single run, no rerun; results/cps_check.json, logs/cps_check.log): NOT ALL FOUR -> dropped
| criterion | threshold | observed | |
|---|---|---|---|
| a) coverage on unseen tasks | mean >= 0.88; >= 85% of systems with >= 0.80 | mean 0.894; 88.8% of systems (minimum over systems 0.18) | pass |
| b) log-only set (model centre, radius from the target's factual residuals) | mean coverage < 0.80 | 0.801 | **fail** (by 0.001) |
| c) median radius against constant-width reuse set | at least 15% smaller | 0.94 against 3.13 (70% smaller; constant set covers 0.903) | pass |
| d) adopt when the lower bound > 0 instead of the point estimate > 0 | harmful share down by >= 1/3 and realised gain >= half | harmful share 0.426 -> 0.162 (down 62%); realised gain 0.110 -> 0.033 (30%) | **fail** (gain) |
Further numbers: the log-only radius around the TwinPrior centre covers 0.887 with a median radius of 1.13 (ours 0.94): the
target's own factual residual quantile is nearly sufficient for the width, so twins add little there. One-sided gain bound
covers 0.904. Triangle-inequality bound from the state set: 6,482 adoptions of 2.7 million pairs, harmful share 0.079,
realised gain 0.005. At 80%: coverage 0.793, 66% of systems with >= 0.80. Coverage by behaviour 0.876-0.924, by block
length 0.868-0.907, by disturbance 0.880-0.916.
Decision by the rule fixed beforehand: the prediction sets do not go into the paper. Thresholds were not changed.
