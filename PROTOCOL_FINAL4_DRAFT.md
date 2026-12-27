# Fourth held-out protocol — DRAFT, not binding (2026-12-27)

Becomes binding only after huan confirms the criteria and the commit is tagged `final-protocol-6`. Until then no
seed >= 50 is generated or processed (code/heldout_guard.py refuses them). Seeds 50–59 are used once (huan's rules of
2026-12-26, memory cfrisk-heldout4-rules); if a criterion fails, no further seeds are opened.

## Scope
Main line since 2026-12-27: cross-task correction of counterfactual gain estimates (ASSUMPTIONS A50–A56).
Held-out data: seeds 50–59 of the six evaluation tasks and seeds 50–54 of the five extra tasks (Tool Hang, PickCube,
PushCube, StackCube, RollBall). World models, queries, twin outcomes and features exactly as in development.

## Method (frozen at the tag)
Gain g = c(y_obs) − c(Y(a')), c(s) = ||(s − goal)/sd_obs||. Estimates: g^ (residual reuse), g^_OI (model prediction).
Corrected gain: XGBoost (400 trees, depth 6, lr 0.05, subsample 0.8, colsample 0.8, pseudo-Huber loss, seed 0) on the
twelve `signed_ratio` inputs (g^/s, g^_OI/s, clipped t-statistic, nine log ratios; scripts/dec_corr_abl.py), target
g/s, s = std of g^ within the file. For a target task the model is trained on all development seeds of the other ten
tasks (twin outcomes) and applied to the target's held-out seeds using factual quantities only.

## Baselines (fixed now)
residual reuse; model prediction; their average; cross-task linear map of the two estimates; XGBoost on the three
signed inputs ("learned shrinkage", the strongest simple baseline on development seeds); XGBoost on the ten base
features + g^/s. Reported in addition, whatever the outcome: an MLP on the method's inputs (another learner).

## Criteria (thresholds to be fixed at the tag; all results reported whatever the outcome)
Metric: OPE error |mean estimate − mean g| on all queries of a file, mean over the four families, per task and seed.
Tests: paired t over seeds per task, Holm over the eleven tasks at 0.05.
- **K1 (primary, vs residual reuse):** mean error over the eleven tasks at most 0.75 × that of residual reuse, lower
  on at least 8/11 tasks, and Holm-significantly higher on at most one task.
- **K2 (vs the strongest simple baseline, learned shrinkage):** mean error at least 15% lower and lower on >= 7/11.
- **K3 (vs the model prediction):** mean error lower and lower on >= 8/11 tasks.
- **K4 (per-query error):** RMSE/s lower than residual reuse on >= 9/11 tasks.
- Reported, no criterion: adoption gain at harmful rate <= 2% and <= 6% (development: not better than averaging the
  two estimates), every per-task number, the failures.
- **Ranking detector (old main line), huan's rules 2–4 unchanged, six evaluation tasks, seeds 50–59:** criterion A
  (margin >= 0.03 on >= 4/6 and nAURC on >= 4/6); MetaCFR-S minus xgb_rank on base features >= 0.010 on average and
  positive on >= 5/6; XGBoost on our inputs listed separately.
- 50–59 counts as confirmation on these eleven tasks, not as evidence for new systems.
