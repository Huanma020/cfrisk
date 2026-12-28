# Protocol for the Meta-World held-out tasks (frozen 2026-12-28, tag mw-protocol-1)

Written after the MW-dev results (A72, A73) and before any dump with true gains exists for an MW-held-out task.

- Method: the corrector exactly as frozen at final-protocol-6 (twelve inputs, XGBoost settings, pseudo-Huber loss).
  Nothing was changed after seeing Meta-World data.
- Sources: the 25 MW-dev tasks of data/mw_split.json, seeds 0–4. Targets: the 25 MW-held-out tasks, seeds 0–4.
  One model is trained once and applied once (scripts/gain_mw_heldout.py). World models and features of the held-out
  tasks come from the unchanged GPU pipeline (scripts/aux/mw_gpu.sh).
- Metric as in the paper: per file |mean estimate − mean true gain|, mean over the four families and five seeds per task.
- Criteria (thresholds are not changed afterwards):
  - H1: mean error ≤ 0.75 × residual reuse, and lower than residual reuse on ≥ 17 of 25 tasks.
  - H2: mean error ≤ 0.85 × boosted trees on the three signed inputs (same sources), and lower on ≥ 13 of 25 tasks.
  - H3: mean error ≤ 0.75 × the model prediction and ≤ 0.75 × the average of the two estimates; lower than the model
    prediction on ≥ 17 of 25 tasks.
  - H4: per-query RMSE lower than residual reuse on ≥ 20 of 25 tasks.
  - H5 (robust to the two-task dominance seen on MW-dev): median over tasks of the ratio to residual reuse ≤ 0.75.
- Also reported, without criterion: the corrector trained on the eleven RoboMimic/ManiSkill tasks applied to the
  held-out tasks (expected to fail, A72a); paired t-tests over seeds per task with Holm correction; results by family.
- Scored once. If criteria fail, this is reported as it is; no further Meta-World tasks exist.
- Claim allowed if H1 and H2 hold: the within-family result holds on tasks of a third family that played no part in any
  choice. The cross-family failure (A72a, A72d, A73) is reported next to it in any case.
