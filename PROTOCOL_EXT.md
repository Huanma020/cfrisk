# Pre-registered external test: BlueROV of the published benchmark (binding from tag ext-protocol-1)

Written 2027-01-02 after review round 2 (3/3/3). Thresholds are mine (Claude); the user has not reviewed them. Committed and tagged
before any BlueROV data is generated. No BlueROV data, model or score existed in this project before.

## Why
On the published benchmarks (HandReach, FetchReach, Ball-in-Cup and their variants; the only systems we did not build) the prior
trained on our population is below residual reuse on 9 of 11 datasets. Development analysis A119 (results/cwm_prior_inc.jsonl):
in physical increments the picture is the same (zero-shot 0.886 / 0.861 / 0.657 against 0.909 / 0.971 / 0.945), the error being an
under-predicted surprise coefficient; adding the other two simulators' benchmark datasets as sources (leave one simulator out)
narrows the loss (system-level map 0.872 / 0.976 / 0.922) without removing it on HandReach and Ball-in-Cup. All of this is post
hoc. The benchmark code has further simulators; BlueROV runs in the installed environment (MuJoCo only) and was never used.
Racetrack, Push-T and PassWater would need installs or downloads that are not approved and are not used.

## Frozen method
- Outcome: physical increments (scripts/cwm_ab_inc.py: prediction = true starting state + read-out predicted change; logged and
  twin outcomes = simulator truth), the benchmark's scored coordinate of BlueROV, DINOv2-S, one-frame history, three seeds of the
  published predictor recipe (scripts/cwm_fit.py), the benchmark's own population and readout pipeline, unchanged.
- Sources: the 338 development image systems in physical increments plus the eleven benchmark datasets of HandReach, FetchReach and
  Ball-in-Cup (each one system). Learner and settings unchanged.
- PRIMARY rule: the system-level map (the same trees on the eight system-level inputs only). Reported as well: the full prior
  (all inputs), both rules trained on the 338 development systems only, best constants on the target's own twins.
- Script: scripts/ext_score.py (runs once, writes results/ext_score.jsonl).

## Target
Dataset `bluerov` of the benchmark (8,192 factual episodes; its evaluation population). One system. If time allows, `bluerov32k`
(same population, four times the factual data) is scored in the same single run as a second line and reported; the criteria apply
to `bluerov`.

## Criteria
- E1 (no loss): R2 of the system-level map >= R2 of residual reuse - 0.01.
- E2: the system-level map is above the model prediction.
- E3 (widening helps): the system-level map with the benchmark sources is not below the one trained on the development systems only.
Reported without thresholds: the interval of (map - residual reuse) over the benchmark's parent bootstrap, whether the map is above
residual reuse, the full prior, the best coefficients of BlueROV.
Expectation stated in advance (mine): E1 is uncertain; on HandReach with four benchmark sources the map lost 0.04.

## Rules
One scoring run; no change of method, sources or thresholds after the tag; a failed criterion is reported as failed in the paper.
One system is one data point: whatever the outcome, the paper must not present it as more than that.

## Amendment 1 (2027-01-02, before any scoring; tag ext-protocol-1a)
The three predictors of `bluerov` (8,192 episodes) stopped at steps 300-400 with a held-out loss of 1.04 in standardised units
(fit logs, seen before scoring): on this dataset the published recipe learns almost nothing, as for our short-block systems.
The benchmark also defines `bluerov32k` and `bluerov128k` (same population and readout, 4 and 16 times the factual data), which are
cheap to generate. All three are scored in the single run. Criteria E1-E3 are unchanged and are now evaluated on each of the three
datasets separately; the paper reports all three lines. Nothing else changes.
