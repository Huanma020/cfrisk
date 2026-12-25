# Iteration round 1 (2026-12-25): self-review of paper @04866ff and plan

huan 2026-12-25: "你自己决定吧，帮我不断迭代，直到 nips 能拿 5 分以上" (autonomous iteration). Scale assumed: NeurIPS
2025 overall rating 1-6 (4 borderline accept, 5 accept). Rules unchanged: held-out seeds 20-39 are used; method changes
are judged on dev seeds 0-9 only; any new held-out claim needs a new frozen protocol on fresh seeds (40+).

## Self-review (as a NeurIPS reviewer), current estimate 3-4 / 6
Strengths: clean problem (ranking non-identifiable counterfactual errors), exact twin ground truth, two frozen
held-out protocols with consistent wins on 12/12 task-sets, honest negative results.
Weaknesses a reviewer will raise, most important first:
W1 Baselines: only single factual scores. No learned failure predictor trained the same cross-task way (linear model,
   MLP on unnormalised features), no in-task upper bound in the main results. "+0.034 AUROC over hand-picked scores"
   looks small without a learned-baseline reference and a headroom reference.
W2 Generality: only one estimator (residual reuse), one world-model class, one training recipe. Does the ranking
   transfer when the target's world model differs from the training tasks' (smaller net, less data, fewer members)?
   Does the approach rank errors of other counterfactual estimators (model prediction T_O)?
W3 Practical value: downstream gains are modest (decision-aware 0.198 vs |g^| 0.208 on held-out 2); acceptance
   decisions not improved.
W4 Method looks engineered (two members with different losses and inputs, proxy nuisance trick); no principle
   explaining why within-file rank normalisation is the right invariance.
W5 Theory is light (Prop 1 from prior work, Prop 2 Cauchy-Schwarz).

## Plan (dev seeds only; tune 0-4 for choices, check 5-9 once)
E0 Rebuild node-local data on rn04 (scripts/regen_pipeline.sh) and check that seed-0 numbers reproduce.
E1 Learned baselines (W1): lin_bce, lin_mse, raw_mlp, raw_lin, base MLP, in-task upper bound.
E2 Estimator generality (W2): same pipeline with target = error of T_O (proxy label for T_O added to proxy dumps).
E3 World-model robustness (W2): target task uses WM variant small / e3 / frac25 / steps5k; detector trained on
   default-WM source tasks, unchanged.
E4 Theory (W4/W5): rank-invariance statement that motivates within-file ranking + cross-task transfer.
E5 If E1-E3 hold on dev: freeze PROTOCOL_FINAL3 (seeds 40-49) for the new claims before generating those seeds.
