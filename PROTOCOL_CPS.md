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
