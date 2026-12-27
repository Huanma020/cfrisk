# Fourth held-out protocol, seeds 50–59 (binding from tag `final-protocol-6`)

Criteria and data plan confirmed by huan on 2026-12-27 ("可以"). Nothing on a seed >= 50 is generated or processed
before the tag: code/heldout_guard.py requires CFRISK_HELDOUT4=1 and code equal to the tag, for data generation too. Seeds 50–59 are used once (huan's rules of
2026-12-26, memory cfrisk-heldout4-rules); if a criterion fails, no further seeds are opened.

## Scope
Main line since 2026-12-27: cross-task correction of counterfactual gain estimates (ASSUMPTIONS A50–A56).
Held-out data: seeds 50–59 of the six evaluation tasks and seeds 50–54 of the five extra tasks (Tool Hang, PickCube,
PushCube, StackCube, RollBall). World models, queries, twin outcomes and features exactly as in development.

## Method (frozen at the tag)
Gain g = c(y_obs) − c(Y(a')), c(s) = ||(s − goal)/sd_obs||. Estimates: g^ (residual reuse), g^_OI (model prediction).
Corrected gain: XGBoost (400 trees, depth 6, lr 0.05, subsample 0.8, colsample 0.8, pseudo-Huber loss, seed 0) on the
twelve `signed_ratio` inputs (g^/s, g^_OI/s, clipped t-statistic, nine log ratios; scripts/gain_final4.py), target
g/s, s = std of g^ within the file. For a target task the model is trained on all development seeds of the other ten
tasks (twin outcomes) and applied to the target's held-out seeds using factual quantities only.

## Baselines (fixed now)
residual reuse; model prediction; their average; cross-task linear map of the two estimates; XGBoost on the three
signed inputs ("learned shrinkage", the strongest simple baseline on development seeds); XGBoost on the ten base
features + g^/s. Reported in addition, whatever the outcome: an MLP on the method's inputs (another learner).

## Criteria (fixed; all results reported whatever the outcome)
Metric: OPE error |mean estimate − mean g| on all queries of a file, mean over the four families, per task and seed.
Tests: paired t over seeds per task, Holm over the eleven tasks at 0.05.
- **K1 (vs residual reuse):** mean error over the eleven tasks at most 0.75 × that of residual reuse, lower on at
  least 8/11 tasks, and Holm-significantly higher on at most one task.
- **K2 (vs the strongest simple baseline):** mean error at most 0.85 × that of the baseline and lower on >= 7/11 tasks.
  The opponent is the simple baseline (avg, lin, signed, base) with the lowest mean error on development seeds 0–9 of
  the eleven tasks, named in ASSUMPTIONS before the tag (`--k2`; `signed` on the tune seeds). If the check split
  changes which one is strongest, K2 uses the new one.
- **K3 (vs the model prediction; tightened by huan 2026-12-27):** mean error at most 0.75 × that of the model
  prediction AND at most 0.75 × that of the average of the two estimates, and lower than the model prediction on
  >= 8/11 tasks.
- **K4 (per-query error):** RMSE/s lower than residual reuse on >= 9/11 tasks.
- **Consequence (huan 2026-12-27):** the correction is written as the main conclusion only if K1 and K2 are both
  met; otherwise the paper reports the outcome as is. Thresholds do not change from 2026-12-27 on. The run happens
  once; if it fails, no further seeds are opened.
- **Order:** eleven-task check on seeds 5–9 → method and baselines final → tag `final-protocol-6` → only then is any
  seed 50–59 generated.
- **Stated in the paper:** the input set was chosen while looking at these eleven tasks, so seeds 50–59 confirm new
  seeds only and say nothing about new tasks. The test in which the method was fixed first and then applied to the
  five extra tasks (A52) is reported separately, with the note that it used the previous version of the method
  (rank inputs) and that RollBall became worse.
- Reported, no criterion: adoption gain at harmful rate <= 2% and <= 6% (development: not better than averaging the
  two estimates), every per-task number, the failures.
- **Ranking detector (old main line), huan's rules 2–4 unchanged, six evaluation tasks, seeds 50–59:** criterion A
  (margin >= 0.03 on >= 4/6 and nAURC on >= 4/6); MetaCFR-S minus xgb_rank on base features >= 0.010 on average and
  positive on >= 5/6; XGBoost on our inputs listed separately.
- 50–59 counts as confirmation on these eleven tasks, not as evidence for new systems.

## Pipeline and development evidence
- scripts/final4_pipeline.sh (data, world models, dumps, proxy events, v3 features, dump_dec2_final4), then
  scripts/final4_score.sh with PART=gain (scripts/gain_final4.py: K1–K4) and PART=rank (ranking detector).
  Results: results/final4_gain.jsonl, results/final4_compare.jsonl, logs/final4/.
- Opponent for the ranking detector, fixed on seeds 0–9 (A40): `xgb_rank` on the ten base features.
- Training data: all development seeds 0–9 of the other ten tasks (six tasks: dump_dec2; extra tasks: dump_dec2x).
- Development evidence: ASSUMPTIONS A50–A56 (tune seeds), A57 (eleven-task check split and script rehearsal).
- Deviations after the tag, if any, are recorded in ASSUMPTIONS.md before scoring and reported.
