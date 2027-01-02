# ASSUMPTIONS and method-change log (cf_risk)

The rule from huan (2026-12-15): the method may change as long as the overall direction stays the same. Every change is logged here with its reason. Gate thresholds are never changed after seeing results.

## Provenance and files
- A1 (2026-12-15) The coordinator's relay HTML-escaped `<`, `>` and `&`. I restored them when saving HANDOFF.md and code/*. No other edits. The pristine code is read-only in `code/orig/` with `SHA256SUMS`.
- A2 The working copies in `code/` differ from orig only in:
  (i) `cfrisk_synth.py`: `run_meta()` provenance (`git: null`, script_sha256, gpu_name, host, python/numpy versions, OMP threads, timestamp). This replaces `git rev-parse`.
  (ii) `meta_lomo.py`: the same provenance plus args and wall time in each jsonl line.
  (iii) `run_day1_synth.sh`: calls the qcpu python (`$PY`, default `~/.conda/envs/qcpu/bin/python`) instead of the system `python3`, and caps BLAS threads at 8 per process (4 procs × 8 = 32 allocated cores).
  None of these changes affect the numerics.
- A3 The git hash is recorded as `null` (coordinator, 2026-12-15) until huan gives a git identity. Nothing is committed. `script_sha256` identifies the code version.
- A4 The pilot was run with an unknown numpy/BLAS build. Ours is qcpu numpy 2.4.6. RFF ridge solves can differ in the last bits across BLAS builds, so "match closely" means the same conclusions and the same numbers to about ±0.01. Bit-identical results are not expected.
- A5 (Day 1, pilot reproduction) AUROC means match HANDOFF §0 to within 0.01: act_dist 0.860, ens_contrast 0.801, rankavg 0.790, ilo_coord 0.698. The rot ratio check gave 0.474–0.538 (pilot 0.47–0.53). Conformal: support ≥ 0.995, flip min 0.821.
  Two differences I can't resolve without the pilot's jsonl:
  - act_dist is best in 99/120 cells (pilot 104/120). It is the near-ties that flip, consistent with BLAS last-bit differences.
  - Switching: HANDOFF says "1–15% worse than the better fixed choice; perfect switching gains 10–15%". Ours, by family: support +3%, uniform +9%, local +24%, flip −3%. Perfect switching gains 19–27% (2.5% on local). By mechanism: lam0 +9%, wall +13%, lam0.5 −6%, lam1 −19%, rot −10%.
  The qualitative conclusion holds: the hand-built switch does not reliably beat the better fixed choice, and an oracle switch would gain a lot. I'm treating this as a difference in how the summary aggregates, not in the code, because the AUROCs agree to three decimals.
- M1 (method change, Day 1 step 4) New mechanism `contact` (`--wall 0.5 --h 0.3 --contact 2.0 --restitution 0.5`). When the pre-contact position crosses the wall, coordinate 0 bounces back (restitution 0.5), and the commanded tangential effect `h·(B a)_{1:}` is reduced by `contact × hit`. With contact = 2 the wall reverses the tangential push (a rebound). Contact depends on eps, so the action response is gated by the disturbance, which creates the interaction.
  - Probe (seed 0, n_q 1000, results/contact_probe.jsonl): contact = 1.0 (pure stick) gave share_interaction 0.13–0.34. That is below the HANDOFF target of ≥ 0.3 in most cells.
  - contact = 2.0 gave 0.34–0.58 in every family × policy cell.
  - Restitution barely matters (1.0 vs 0.5 differ by ≤ 0.01).
  - Chosen on dev seed 0. This is a mechanism-design parameter, not a gate threshold.
- M2 (method change, Day 1 step 5 / G0) torch backend `code/torch_models.py`: E = 5 batched MLP members, 3×256 SiLU, predicting the increment, each on its own bootstrap sample. It also replaces the RFF in the K = 3 cross-fit fold models, VarModel and PairContrastModel. AdamW, wd 1e-4.
  - Schedule chosen on lam1 / uniform / seed 0, by RR and OI error against RFF (results/torch_steps.jsonl, 11 runs): **20k steps, batch 256, lr 3e-3, cosine decay**. OI error 0.0845 vs RFF 0.0815; HANDOFF's 3k steps at lr 1e-3 gave 0.0961.
  - Larger batches (1024, 4000) were worse, longer training at batch 256 was better, and wd 0 vs 1e-4 made no difference.
  - Fit ≈ 100 s per run on one A6000, with 4 processes per GPU. RFF stays available as `--backend rff`.
- F1 (finding, G0) The best single score depends on the backend.
  - RFF: act_dist is best in 163/200 cells (mean AUROC 0.860).
  - MLP: act_dist mean is 0.798; rankavg is best in 144/240 cells (0.906), ens_contrast 0.883, contrast_norm 0.855.
  - The MLP's contrast error is larger and varies with the state, so it dominates R_rr. Only half of the pilot's direction reproduces: the ensemble scores keep their direction, but "act_dist dominates" is specific to RFF.
  - Consequence: on robots (MLP world models) rankavg is an additional must-beat baseline next to act_dist and contrast_norm.
- M3 (reporting change, not a gate change) `meta_lomo.py` now also reports `rankavg` (the sum of within-system ranks of ens_contrast, contrast_norm and ilo_coord, as in cfrisk_synth), with `meta_minus_rankavg` and nAURC. G1(a) is still judged against act_dist as pre-registered. results/meta_g1_v1.jsonl is the gate input; results/meta_*_v2.jsonl adds the rankavg columns.
- A6 (DESIGN_zh.md received after Day 1 finished; saved with `&lt;` decoded, nothing else changed) Checked against what was run:
  - G1(a) in DESIGN reads "≥ 3/5 mechanisms"; we now have 6 (with `contact`), and the result was 6/6, so it passes either way.
  - DESIGN §12 says G1 thresholds were set after the pilot, so G1 is a direction check only. The report should say this.
  - DESIGN §3.1 normalises act_dist per dimension by the data std. On TwinWorld every action dimension is U[-1, 1] (or similar for narrow), so this changes nothing there. It must be implemented for the robots (28-dim chunks).
  - DESIGN §3.2 already lists rankavg as the zero-training ablation, which matches M3.
  - DESIGN §10 specifies 3×512 world models for robots (CalVer-P spec), while HANDOFF Day-1 step 5 specifies 3×256 for TwinWorld. I follow both, per setting.
- M4 (Day 2 start, env wrappers; G2 replay criterion) `envs/robomimic_env.py`, `envs/maniskill_env.py`, `tests/replay_test.py`. What exact replay needed, found by diffing state after restore:
  - RoboMimic
    1. MuJoCo `mjSTATE_INTEGRATION` instead of time/qpos/qvel: solver warm-start, ctrl, applied forces.
    2. Re-apply mj_setState after mj_forward, because forward perturbs the warm-start by ~1e-14, which contact amplified to 1e-5.
    3. Python state of the env, robot, composite and part controllers, history buffers (`recent_*`) and observables (sampling timers and caches feed `object-state`).
    4. Delete attributes created lazily after the snapshot (gripper `goal_qvel`, `vels`).
    5. **Load each demo's own model XML** (`model_file`). Object sizes are randomised per env build, so without it two instances differ by up to 1e-2. rn05's gen_data.py did not do this.
    6. `reset_to_logged(demo, state)` starts from a canonical python snapshot taken right after loading the model.
  - ManiSkill
    1. state_dict, the controllers' tensor state and the elapsed steps.
    2. PhysX `pack()`/`unpack()` changed nothing.
    3. State round trips are **not idempotent**: articulation root pose float32 round-off of ~1.5e-8 per trip, with no fixed point within 3 trips.
    4. PhysX keeps hidden history (contact/broadphase), so restoring the same state after a different history diverged on 2/100 states (up to 5e-2 through contact chaos). Restoring a reference state and stepping once still left 1–2/100.
    5. Fix: **rebuild the scene** (`reset(seed=0, reconfigure=True)`, the same scene all episodes use, since plain resets never reconfigure) before every restore. Exact on 300/300, at ~0.12 s per restore.
  - Protocol consequence: as in the spec (§1.2), every label, replay and twin branch = canonical restore(stored chunk-start state) + step. A restored state is never re-snapshotted. The replay test's PRIMARY metric follows this protocol: replay in the same instance after unrelated steps, and in a second instance with a different history. "Snapshot of a restored state" is reported only as a diagnostic: exact on RoboMimic; up to 5e-2 on ManiSkill because of the non-idempotence above. The 1e-5 threshold is unchanged.
  - Native stochasticity: none. All 6 sims are deterministic given the full state (repeated canonical restores are bit-identical), so the only disturbance is hidden state (velocities, controller state).
- A7 (2026-12-15, git) huan set up the private repo Huanma020/cfrisk (deploy key ~/.ssh/cfrisk_deploy, host alias `github-cfrisk` in ~/.ssh/config; the original config is backed up at ~/.ssh/config.bak-cfrisk-20261215). Local identity: Huanma020 / huanma921@gmail.com, the same as cfnoise.
  - From now on, result lines record `git` (the HEAD commit) and `git_dirty` via `code/provenance.py`.
  - All lines written before the first commit keep `git: null`. Their code version is identified by `script_sha256`.
  - `scripts/g1_check.py` is deliberately left byte-identical, so its pre-registration hash (ef65f40b…) still matches results/gates.jsonl.
  - .gitignore keeps data, dumps, checkpoints and per-run stdout out of the repo. The raw jsonl files are small (≤ 1.6 MB) and are committed.
- M5 (Day 2, robot pipeline) Data and queries (data/collect.py, data/queries.py, PROTOCOL_G2.md).
  - RoboMimic transition counts and dimensions match the spec exactly (lift 39,293 × 23, can 84,463 × 27, square 109,385 × 27). They are deterministic, so they are generated once and do not depend on the seed.
  - ManiSkill uses our own episode seeds, 10^6·(seed+1) + 1000k + i (rn05 used 1000k + i). PullCube seed 0: 70,500 × 45, and PPO success by sigma is 1.0 / 1.0 / 0.99 / 0.94 / 0.66.
  - The test split is 20% of demos/episodes with RandomState(1000 + seed). It now varies with the seed, unlike rn05 (spec problem 2).
  - The query events are shared by all four families.
  - RoboMimic `support` is the chunk of the nearest training transition from another demo, since the human behaviour policy can't be re-sampled. ManiSkill `support` is a fresh closed-loop PPO chunk with the event's sigma.
  - Query set size: 20k events on RoboMimic (all test transitions on Lift, 8,218). ManiSkill was reduced to 10k events: each twin needs a scene rebuild (0.12 s), and PullCube seed 0 at 20k took more than 25 min under CPU contention. PullCube seed 0 keeps its 20k. With n = 10k the AUROC standard error is about 0.005.
- M6 World model schedule, chosen once on can / seed 0 / training split / 90-10 demo split (results/wm_schedule.jsonl, 4 configs):
  - 20k steps, batch 512, lr 3e-3, cosine, 3×512, E = 5. Validation MSE 0.0728; the alternatives scored 0.0743–0.0793.
  - Train MSE is 0.004, an order of magnitude lower: the gap is the hidden-state (velocity) disturbance.
  - Inputs, including actions, are standardised (code/torch_models.MLPRegs); the spec used raw actions in [-1, 1]. This is a minor difference.

## M7. Robot feature set v2 (2026-12-15, before any 6-task MetaCFR result)
- Why: partial seed-0 LOTO (4 tasks) gave MetaCFR +0.009/+0.020/−0.003/+0.026 over the best single score, below the G3 bar (+0.03).
  DESIGN §3.1 lists robot extras (velocity proxy, gripper state) that were not yet implemented.
- Added factual-only features: vel_proxy (squared standardised displacement over the previous logged chunk of the same demo;
  0 when no history), grip_change (mean |Δ gripper command|), act_dist_pos / act_dist_rot (action distance split by
  translation / rotation), contrast_max and ens_contrast_max (peak coordinate instead of sum).
- No truth/ import; test_no_truth_import passes. Seed-0 dumps of lift/can/square/pullcube are recomputed (WM retrained with
  the same seed, so base features are reproducible up to GPU nondeterminism). Selection among feature sets stays nested
  (training tasks only). The G2 criteria do not depend on features and are unchanged.
- MetaCFR grid under v2 (still ≤ 8 configs, nested): model {ridge, mlp} × feats {v2, v2_no_act_dist, v1, v1_no_act_dist},
  pool = robots only (TwinWorld dumps have no v2 features; robots+tw was never selected in the 4-task partial run).
- M7 outcome (seed 0, 4 tasks, nested LOTO): v2 changes little. Meta − best single: can +0.009 (v1 chosen), lift +0.020 (v1),
  pullcube −0.011 (v2, was −0.003), square +0.027 (v2, was +0.026). The new features are weak on their own (vel_proxy
  0.41–0.76, grip_change 0.34–0.77); ens_contrast and robs stay the strongest. Kept in the grid; nested selection decides.

## A8. huan decisions relayed 2026-12-15 ("都按你建议的来")
- Robot env wrappers shared with cfnoise read-only: envs/ stays in ~/cfrisk, verified to import standalone (no cfrisk
  imports), interface + known limits in envs/README.md.
- rankavg added to the G3 must-beat list: PROTOCOL_G3.md (with disclosure of the partial results seen beforehand).
- Slurm 19707 renewal handled by huan (reminder on 12/21).

## A9. Continue improving MetaCFR after G3 FAIL (huan, 2026-12-16: "我们能稳定的好一点已经是正面的了，下面需要我们对这个方法进行调参，改进等等继续深入")
- G3 stays recorded as FAIL (reports/g3.md); thresholds are not changed retroactively.
- Tuning protocol (fixed before any tuning run): every variant is judged by leave-one-task-out on dev seeds 0–4 only
  ("tune" split: train on the other 5 tasks' seeds 0–4, test on the held-out task's seeds 0–4). The winner is then
  checked once on dev seeds 5–9 ("check" split, same LOTO). Metric: per-task AUROC(top-20% event error) margin over
  the best score on the PROTOCOL_G3 list, plus nAURC. Results: results/meta_dev.jsonl (scripts/meta_dev.py).
- Final claim only on held-out seeds 20–29 under a new pre-registration written before those seeds are generated.
- Fairness note: single scores have no tuning knobs; the tuning budget spent on MetaCFR is logged per variant so it can
  be reported.

## M8. In-task calibration from factual proxy events (2026-12-16, tune split only)
- Diagnostic (meta_dev --intask, tune seeds): training MetaCFR on the SAME task's twin labels (seeds 0–2 -> test 3–4)
  gives +0.041 mean margin, 6/6 tasks >= +0.03 (wide MLP +0.048), vs +0.019 for cross-task LOTO. Seed noise of the
  mean margin is ~±0.001. So features suffice; cross-task transfer is the bottleneck.
- Twin labels are not available on a new task, but its factual logs are. features/proxy.py builds proxy events from the
  held-out task's own TEST-split logged transitions (anchor i, partner j from another demo among the k<=32 nearest
  states; a' = a_j; label = || inc_j − T_R ||^2). No twin data, no truth/ import (test passes).
- The proxy label is dominated by state mismatch (Spearman with state distance 0.735 on can s0), so state distance
  (normalised by its task median) is a nuisance input; twin queries have exactly 0 and predictions use 0.
- Variants are judged on the tune split as in A9.
- M8 outcome so far (tune split, mean margin over PROTOCOL_G3 best; base +0.019, 1/6): proxy-only (no twin labels at
  all) −0.002..+0.003 overall but +0.023..+0.027 on the three ManiSkill tasks and −0.04..−0.07 on can/square;
  cross-task twin + in-task proxy (nuis) +0.022 (w=1), +0.023 (w=3), +0.025 with bce loss; ctx + 10k steps +0.025.
  Combinations do not stack (~+0.025 plateau). ~25 variants tried on the tune split: risk of tune-split overfitting;
  the check split (seeds 5–9) is still untouched.
- M8b (model-corrected proxy label e_corr = ||inc_j + mu(z_i,a_j) − mu(z_j,a_j) − T_R||^2; filters on neighbour rank
  and time gap): proxy-only improves can/square a little (square −0.042 -> −0.002 with corr+kmax 8) but mix variants do
  not improve (+0.020..+0.025). Negative; proxy direction plateaued on the tune split.

## A10. Check-split candidates (fixed 2026-12-16 BEFORE any seed 5–9 MetaCFR-variant run)
Rule: the top variants by tune-split mean margin with nAURC >= 5/6, plus the base config for reference. Each is run
ONCE on the check split (LOTO on seeds 5–9, scripts/meta_dev.py --split check, training seed 0). No further selection
on the check split; whatever comes out is reported.
- base   = {} (current MetaCFR choice: MLP 2x64, v1, mse, 3k steps)            tune +0.0191, 1/6, nAURC 6/6
- C1     = {"ctx":1,"steps":10000,"cosine":1}                                  tune +0.0254, 2/6, nAURC 6/6
- C2     = {"proxy":"mix","nuis":1,"w_proxy":1.0,"loss":"bce"}                 tune +0.0254, 2/6, nAURC 5/6
- C3     = {"ctx":1}                                                           tune +0.0247, 1/6, nAURC 6/6
- C4     = {"proxy":"mix","nuis":1,"proxy_label":"corr","loss":"bce"}          tune +0.0249, 2/6, nAURC 5/6
C2/C4 need proxy dumps for seeds 5–9 (scripts/proxy_all.sh with SEEDS="5 6 7 8 9"; same code, no tuning).
- A10 outcome (check split, seeds 5–9, run once each): base +0.0222 (1/6, nAURC 5/6); C1 +0.0228 (1/6, 6/6);
  C2 +0.0277 (2/6, 6/6); C3 +0.0245 (2/6, 6/6); C4 +0.0269 (2/6, 6/6). The tune-split gain of C2 over base (+0.006)
  replicates on the check split (+0.0055). No variant reaches >= +0.03 on 4/6. C2 (cross-task twin + in-task factual
  proxy events with state-distance nuisance, BCE on top-20%) is the current best MetaCFR variant.

## M9. Extra TRAINING-only tasks (huan approved DOWNLOAD_REQUEST.md, 2026-12-16)
- Downloaded (~390 MB, node-local): ManiSkill RL demos + PPO ckpts for PickCube, PushCube, StackCube, RollBall;
  RoboMimic tool_hang ph low_dim_v15.hdf5 (ph only; collect.py skips a missing mh file).
- Replay test: 5/5 new tasks exact (0.0 same- and cross-instance, 100 states each).
- Same pipeline and protocol as the 6 evaluation tasks (data, queries, WM, features), seeds 0–9. These tasks are only
  ever used as MetaCFR TRAINING tasks; evaluation tasks and G3/A10 definitions unchanged. Their dumps go to the same
  dump directory; meta_dev.py gets an explicit evaluation-task list so they are never held out.

## A11. M9 evaluation plan (fixed 2026-12-16, before any extra-task result)
- Variants (no new tuning): base+extra = {"extra":1}; C2+extra = {"extra":1,"proxy":"mix","nuis":1,"w_proxy":1.0,"loss":"bce"}.
  Held-out tasks are always the 6 evaluation tasks; extra tasks (tool_hang, pickcube, pushcube, stackcube, rollball)
  only add training data.
- Step 1: tune split (seeds 0–4) once both are available for all 5 extra tasks; compare with base +0.0191 / C2 +0.0254.
- Step 2: check split (seeds 5–9), each variant run once, reported whatever the outcome.
- If an extra task's pipeline fails, it is dropped and that is reported; no other selection over which extra tasks to use.
- A11 step 1 (tune split, seeds 0–4, run once each, 2026-12-16 22:10): base+extra +0.0207 (2/6, nAURC 6/6) vs base
  +0.0191 (1/6); C2+extra +0.0263 (2/6, nAURC 5/6) vs C2 +0.0254 (2/6). Gains are small (+0.001..+0.002 mean);
  pokecube/pullcube/liftpeg improve (+0.006..+0.013 for C2), can drops (C2 +0.002 -> −0.012). No pipeline failures.

## A12. Five improvement directions (huan 2026-12-17: "五个都要尝试"); tune split only
The check split (seeds 5–9) has been used twice (A10, A11) and is frozen until huan decides between (A) new check
seeds 10–19 and (B) tune split only + final held-out 20–29. All five are judged on the tune split (seeds 0–4, LOTO over the
6 evaluation tasks), each variant run once and logged; no threshold changes.
1. Decision layer (scripts/decision_dev.py): per query choose residual reuse (RR) or the model prediction (OI).
   Rules learned on training tasks only: (a) switch classifier P(e_rr > e_oi) with threshold chosen on the training
   tasks; (b) risk-score rule (C2 score; use OI above a training-chosen quantile). Metric: per file mean error of the
   chosen estimate relative to always-RR (lower is better), plus always-OI and oracle min(e_rr, e_oi) for reference.
2. Proxy importance weighting: a discriminator between the held-out task's proxy events and its query features
   (factual features only) gives weights w = p/(1−p) (clipped); proxy events are resampled by w.
3. Task-agnostic per-coordinate summaries (feature set v3): max, top-3 share and median of the per-coordinate
   contributions of ens_contrast, contrast, robs, sig2(a') and ilo. Recomputed from cached world models
   (/var/tmp/cfrisk/wm), base features checked against the existing dumps.
4. Stacking: rank-average of the predictions of C2 and C3 ({"ctx":1}).
5. Conformal upper bound on e_rr: calibrated on training tasks (LOTO) with task-scale normalisation by a factual
   quantity; report coverage at alpha = 0.1 and bound size on the held-out task; variants absolute / risk-normalised.
- A12 outcomes (tune split, seeds 0–4; each variant run once):
  1. Decision layer: learned RR/OI switch reduces mean error by at most ~1% (relative error 0.989–0.998 with the
     threshold chosen by inner LOTO; best costw=sqrt) vs the oracle 0.768 and always-OI 1.853. Negative: the switch is
     hard to learn from factual features (consistent with the interaction term being unidentifiable).
  2. Proxy importance weighting: C2 +0.0254 -> +0.0260 (C2iw); proxy-only +0.003 -> +0.009 (can −0.059 -> −0.031).
     Small.
  3. v3 per-coordinate summaries (15 features; recomputed base features identical to the dumps, max |log diff| 0):
     v1+v3 alone +0.0197; with ctx (C3v3) +0.0304 (vs C3 +0.0256), all six tasks >= +0.023.
  4. Stacking (equal-weight rank average, weights fixed a priori): C2+C3 +0.0308 (2/6); C2iw+C3 +0.0310 (3/6);
     C2+C3v3 +0.0332 (3/6, every task >= +0.021, nAURC 6/6); C2iw+C3v3 +0.0335 (3/6); adding C3 to it +0.0328.
  5. Cross-task split conformal (alpha 0.1): normalising by (median robs + ens_contrast) gives bounds 1.2–4.1x the mean
     error with coverage 0.83–0.97 (under-covers on lift 0.83 and can 0.84); absolute and Mondrian bounds are 18–66x
     the mean error and still under-cover on can/lift. Tasks are not exchangeable, so there is no coverage guarantee
     across tasks.

## A13. Check of the A12 winner (huan 2026-12-17: "种子不用换" -> no seeds 10–19; keep dev seeds 0–9)
Fixed BEFORE the run: one primary candidate, stack C2+C3v3 (equal-weight rank average of
C2 = {"proxy":"mix","nuis":1,"w_proxy":1.0,"loss":"bce"} on v1 features and C3v3 = {"feats":"v1v3","ctx":1}).
Run once on the check split (seeds 5–9), reported whatever the outcome. Components C2 and C3v3 alone are reported too,
not used for selection. Disclosure: this is the third use of the check split (A10, A11, A13), so it is no longer a
clean hold-out; the final claim stays with held-out seeds 20–29 under a new pre-registration.
Needs v3 dumps for seeds 5–9 (scripts/feat_v3.py from the cached world models; same code).
- A13 outcome (check split, run once): stack C2+C3v3 +0.0340, >= +0.03 on 4/6 (can +0.034, lift +0.061, liftpeg
  +0.037, pullcube +0.032; pokecube +0.019, square +0.021), nAURC lower on 6/6. Components: C2 +0.0277 (2/6),
  C3v3 +0.0300 (3/6). On this split the G3-style thresholds are met, but G3 itself stays FAIL (selection happened after
  G3 and the check split has been used three times). Next: freeze this method and pre-register the held-out run.

## A14. Final run frozen (huan 2026-12-17: "好"; and "你不要停止迭代，不断进化我们的方法")
- PROTOCOL_FINAL.md approved; code frozen at tag final-protocol; the held-out pipeline runs from a worktree at the
  tag (~/cfrisk_final) so ongoing development in ~/cfrisk cannot change it (guard: code/heldout_guard.py).
- Development continues on dev seeds 0–9 (tune split for selection). Versions after the tag are reported on dev seeds
  only; seeds 20–29 are used once, for the frozen MetaCFR-S.
- A14 fix (2026-12-17 06:15): the first held-out launch from the worktree failed immediately because data/collect.py,
  data/queries.py and data/__init__.py were never in git (.gitignore had `data/`). No seed 20–29 data, query, dump
  or result was produced (checked: no seed2x directories). Fix: .gitignore now ignores data/* except data/*.py; the
  three files are committed unchanged. Tag `final-protocol` (already pushed) is void and left in place; the frozen code
  is tag `final-protocol-2`, and the guard checks that tag. The method, thresholds and protocol are unchanged.
- A11 step 2 (check split, run once each, 2026-12-17): base+extra +0.0229 (1/6, nAURC 6/6) vs base +0.0222;
  C2+extra +0.0272 (2/6, nAURC 5/6) vs C2 +0.0277. The small tune-split gain from the extra training tasks does not
  replicate; extra tasks are not part of the method (the frozen MetaCFR-S does not use them).
- Held-out pipeline launched 2026-12-17 06:15 from worktree ~/cfrisk_final at tag final-protocol-2.

## A15. Post-freeze development round 1 (dev seeds, tune split only; huan: "不要停止迭代")
- C2 with v3 features (proxy events recomputed with v3 via CFRISK_PROXY_V3; labels identical): C2v3 +0.0243 alone;
  stack C2v3+C3v3 +0.0324 < C2+C3v3 +0.0332; C2v3+ctx hurts can (−0.046). Negative.
- Third stack member: C3v3 with pair loss +0.0304 alone, BCE +0.0256, other seed +0.0291, wide (3x256, 10k cosine)
  +0.0304 alone with >= +0.03 on 4/6. Stacks: C2+C3v3+C3v3wide +0.0354 (3/6, every task >= +0.026, nAURC 6/6);
  +C3v3pair +0.0338; +C3v3bce +0.0336; other-seed +0.0333. Gains now ~+0.002, close to the ~±0.001 seed noise.
- Dev candidate v2 = C2 + C3v3 + C3v3wide (not evaluated on the check split yet; held-out seeds are reserved for the
  frozen v1).

## A16. Post-freeze development round 2: auxiliary ensemble features (dev seeds, tune split)
- An independently trained auxiliary E=5 ensemble (seed+500, same training split and schedule; factual data only)
  scores the residual-reuse estimate of the original world model (the estimate itself is unchanged). New features
  (features/factual.py FEATS_AUX): aux_dev = ||c_aux − c_wm||^2 (proxy for the contrast-error term e_Delta), its max
  coordinate, aux ensemble contrast spread, 10-member contrast spread, aux_dev relative to the spreads.
  scripts/aux_dump.py -> /var/tmp/cfrisk/dump_aux (tune seeds); ~1 min per task x seed.
- Alone, aux_dev ~ ens_contrast (can s0: 0.746–0.854 vs 0.768–0.872); aux_dev_rel ~0.5 (uninformative).
- C3aux (v1+v3+aux, ctx) +0.0323 alone (C3v3 +0.0304); C3auxwide +0.0290; v1+aux without ctx +0.0197.
  Stacks: C2+C3aux +0.0349; C2+C3aux+C3auxwide +0.0365 (3/6); C2+C3v3+C3v3wide+C3aux+C3auxwide +0.0364 (5/6 >= +0.03,
  but can/pokecube at +0.031/+0.030 are at the boundary). Gain over A15 (+0.0354) is ~+0.001, i.e. within noise.

## A17. Dev round 3: nested stacking weights (tune split)
- scripts/nested_stack.py: weights on the simplex (step 0.1) chosen per held-out T by inner LOTO over the other tasks
  (T's labels never used). Members C2, C3v3, C3aux: nested +0.0347 vs equal weights +0.0348 (both 3/6). Learned
  weights put more on C3aux (0.4–0.6) but do not help. Negative: equal-weight rank averaging stays.

## A18. Final held-out result (PROTOCOL_FINAL, seeds 20–29, tag final-protocol-2)
PRIMARY PASS: margin >= +0.03 over the oracle-best single score on 4/6 (can +0.032, lift +0.055, liftpeg +0.039,
pullcube +0.035; pokecube +0.024, square +0.019), nAURC lower on 6/6. G4 PASS: significantly positive 6/6 after Holm
(p <= 5e-7), none negative. Mean AUROC 0.867 vs oracle-best 0.833, ens_contrast 0.829, train-selected 0.825,
act_dist 0.665. Report: reports/final.md. Seeds 20–29 are now used; later versions are dev-only.

## A19. Dev round 4: temporal proxy events (tune split)
- Diagnostic: Spearman between single-score AUROCs on proxy labels and on twin labels, per task. Neighbour proxies
  (other demo): can 0.10, square 0.55, lift 0.73, liftpeg 0.83, pokecube 0.85, pullcube 0.97.
- New temporal proxies (features/proxy.py temporal_partners; CFRISK_PROXY_MODE=temporal): partner j = i + k, k in 1..8,
  same demo (tiny state mismatch, local-type a'). Spearman: can 0.83, square 0.88, lift 0.82, pullcube 0.90,
  liftpeg 0.68, pokecube 0.35. Complementary to neighbour proxies.
- In C2 they do not help: C2temp +0.0240, C2both +0.0249 (C2 +0.0254); stacks C2both+C3aux+C3auxwide +0.0360,
  C2temp+... +0.0356 (dev best stays ~+0.0365).
- Fully factual detector (proxy-only, NO twin labels from any task): neighbour proxies +0.003 -> temporal +0.0228 ->
  both +0.0238 (2/6, nAURC 5/6; lift +0.054, liftpeg +0.039, pullcube +0.027, pokecube +0.023, square +0.005,
  can −0.005). BCE and wide variants are worse (+0.0133, +0.0205). A zero-twin-label detector already beats the
  oracle-best single score on average (base cross-task MetaCFR was +0.019).

## A20. Downstream experiments (huan 2026-12-18: "两个都尝试一下" = planning-style improvement and OPE); tune split
- scripts/downstream.py. Progress cost c(s) = ||(s − goal)/sd_obs||, goal = last logged state of the demo. Per event
  and family: true gain g = c(y_obs) − c(Y(a')), predicted g^ = c(y_obs) − c(T_R). (1) Safe improvement: adopt a' iff
  g^ > 0 and risk rank <= q; area under the realized-gain curve over q and harmful-adoption rate. (2) Selective OPE:
  |mean g^ − mean g| on the states kept after dropping the riskiest, keep fraction 0.5..1.0.
- State-error risk (current MetaCFR-S target) does not transfer to decisions: (1) every filter, including the
  state-error oracle, lowers the realized-gain area vs adopting all (+0.036 -> +0.019 MetaCFR-S, +0.032 oracle) while
  halving harmful adoptions (0.115 -> 0.059); (2) selective OPE error 0.262 for MetaCFR-S vs 0.255 ens_contrast,
  0.231 state-error oracle, 0.150 decision-error oracle |g^ − g|.
- Decision-aware MetaCFR (scripts/dec_dump.py, dump_dec): same factual features + |g^| and c(y_obs); target = rank of
  |g^ − g| (twin labels of training tasks only). AUROC margin over the PROTOCOL_G3 list +0.0495 (4/6); vs the new single
  score |g^|: higher on 4/6 (lift 0.877 vs 0.893, can 0.847 vs 0.829). Selective OPE error 0.213 (best non-oracle; ens_contrast
  0.255, |g^| 0.224, MetaCFR-S 0.262). Safe improvement area +0.017 (no filter beats adopting all on this metric; the
  area metric rewards coverage; a harm-constrained formulation is needed).

## A21. Second held-out set: seeds 30–39 (huan 2026-12-18: "可以")
- For the zero-twin-label and decision-aware variants (and any other post-freeze version). Two phases:
  (1) now: data only (collection, queries with twin outcomes) under CFRISK_HELDOUT2=1, run from a worktree at a fixed
  commit; no world model, feature, score or metric is computed and nothing is printed besides file counts;
  (2) after PROTOCOL_FINAL2.md is written and tagged `final-protocol-3`: world models, features, scoring.
  Guard: code/heldout_guard.py (data_only=True only for data/collect.py and data/queries.py).
- Development continues on dev seeds 0–9 only.

## A22. Harm-constrained safe improvement (tune split)
- Metric: max realized gain over operating points with harmful-adoption rate <= B (B = 0.02/0.04/0.06), same sweep
  resolution for all methods (curve summary; operating points are not chosen on training tasks).
- 1-D: a plain margin on the predicted gain (adopt iff g^ > kappa) dominates every risk-rank filter, including both
  oracles: at B=0.02 kappa 0.054 vs decision-error oracle 0.035, state-error oracle 0.024, MetaCFR-S 0.015.
  Decision errors concentrate where g^ is near 0.
- 2-D (kappa AND risk rank <= q): risk adds little on top of kappa: at B=0.02 kappa 0.054 -> ens_contrast 0.057,
  rankavg 0.056, MetaCFR-S 0.056, decision-aware MetaCFR 0.056, |g^| 0.054; oracles 0.065 (state) / 0.071 (decision).
  The 2-D sweep has more operating points than the 1-D kappa sweep, so its +0.002 is optimistic.
- Reading: there is headroom (+20–30% with oracle risk) but factual risk scores capture only a small part of it in this
  decision; the gains in error-ranking AUROC do not carry over to this downstream use. Reported as an analysis result.

## A23. Learned adoption rule vs gain margin (tune split, 2026-12-19)
- Idea: replace the margin rule (adopt iff g^ > kappa) by a classifier P(g > 0) trained with BCE on the other
  evaluation tasks' twin outcomes (LOTO), inputs = v1 + v3 + |g^| + c(y_obs) + rank(g^+), rank(g^-), 1[g^>0]
  (scripts/gain_clf.py; dec_dump.py now also stores g and g^). Same 100-point sweep for both 1-D rules; 10x10 for the
  combined rule (kappa AND P > tau).
- Result, mean realized gain at harm <= B:
  B=0.02: kappa 0.0542, classifier 0.0466, kappa+classifier 0.0506
  B=0.04: kappa 0.0578, classifier 0.0534, kappa+classifier 0.0564
  B=0.06: kappa 0.0589, classifier 0.0562, kappa+classifier 0.0583
  Classifier wins only on square (0.014 vs 0.010 at B=0.02). Negative: the learned rule does not transfer across tasks
  better than the plain margin. Not pursued further; the downstream claim stays "risk ranking adds little to a gain
  margin in this decision" (A22).

## A24. Zero-twin-label detector with v3 features (tune split, 2026-12-20)
- New proxy dump: temporal partners + v3 per-coordinate features (CFRISK_PROXY_MODE=temporal CFRISK_PROXY_V3=1,
  /var/tmp/cfrisk/dump_proxy_temp_v3, seeds 0–4). Proxy-only training (no twin labels from any task), nuis=1.
- Mean AUROC margin over the PROTOCOL_G3 list (tune): v1 +0.0228 (reproduces A19), v1+ctx +0.0141, v1v3 +0.0250,
  v1v3+ctx +0.0118. File-level context hurts here: it is fitted on proxy-event files whose feature distribution differs
  from the query files. v3 helps a little (+0.002).
- Equal-weight stacks: ZL_v1v3+PXboth +0.0259 (2/6), ZL_v1v3+PXboth+PXtempwide +0.0263 (2/6, can +0.000), nAURC 6/6.
  Best zero-label so far is +0.026 (previous +0.024); the twin-label MetaCFR-S reaches +0.033 on the same split.
  can stays at about 0 for every zero-label version.
- (A first launch omitted --variants extra and ran the default variant three times; those meta_dev.jsonl lines are
  labelled variant=base and their pred dirs were deleted.)

## A25. Paper build environment (huan 2026-12-20: "全部同意")
- Installed tectonic from conda-forge into a separate env /var/tmp/cfrisk/texenv (`conda create -p /var/tmp/cfrisk/texenv
  -c conda-forge tectonic`); TeX bundle cache /var/tmp/cfrisk/texcache. qcpu, drivers and CUDA untouched.
- Paper: paper/main.tex + refs.bib + checklist.tex, built by paper/build.sh -> paper/main.pdf (main text ends on page 8).

## A26. Second held-out run frozen (huan 2026-12-21: "帮我继续迭代论文和实验")
- PROTOCOL_FINAL2.md: seeds 30–39, A = MetaCFR-S replication (same criterion as PROTOCOL_FINAL), B = zero-twin-label
  ZL-S (mean margin > 0 and Holm-significant positive on >= 3/6, none negative), C = decision-aware MetaCFR (selective
  OPE error below ens_contrast and |g^| on average and below ens_contrast on >= 4/6). Thresholds fixed before any
  seed 30–39 world model, feature or score exists. Code frozen at tag final-protocol-3; run from ~/cfrisk_final2.
- Pre-tag changes: dec_dump.py (env dirs + guard), meta_dev.py (`_final2` prediction dirs), scripts final2_*.
  Dry runs on the tune split reproduce dev numbers exactly. Method A code identical to final-protocol-2 except additive
  proxy/v3 options and the guard.

## A27. Diagnostic: why zero-label stays at ~0 on Can (dev seeds 0–4 only; no method change)
- Can tune AUROC: contrast_norm 0.859 (best single); ZL_v1v3 0.867, PXboth 0.854, PXtempwide 0.849, ZL-S 0.860;
  C2 0.862; C3v3 0.885. Proxy-trained members all sit at the single-score level on Can; only the twin-label member
  clears it, so ZL-S lacks the component that carries the Can gain.
- ZL-S minus best single on Can by family: support +0.038, local -0.007, flip -0.003, uniform -0.025.
- Rejected explanations: (i) uniform action changes exceed the proxy action range (100% above proxy q90) on every
  task, yet ZL-S wins uniform on Lift (+0.109); (ii) Spearman agreement between proxy-label and query-error feature
  correlations is not lower on Can (uniform 0.64 vs Lift 0.39). Script: scratch zlcan.py (analysis only, not kept).
- Paper Sec. 5.2 sentence "cause remains to be determined" replaced by these facts.

## A28. Second held-out result, seeds 30–39 (PROTOCOL_FINAL2, tag final-protocol-3; scored once 2026-12-21)
- Pipeline from worktree ~/cfrisk_final2 at the tag (code clean; only results/ and logs/ differ, hence git_dirty=True in
  the result lines). Outputs complete: 240 query dumps, 240 v3, 60+60+60 proxy dumps, 240 decision dumps.
- A (MetaCFR-S replication): PASS. Margins can +0.032, lift +0.056, liftpeg +0.036, pokecube +0.025, pullcube +0.035,
  square +0.021 (>= 0.03 on 4/6), nAURC 6/6, Holm-significant positive 6/6 (p <= 6.1e-6). Mean AUROC 0.867 vs 0.833.
- B (ZL-S, no twin outcome): PASS. Margins can +0.017, lift +0.054, liftpeg +0.027, pokecube +0.028, pullcube +0.028,
  square +0.012; mean +0.028 > 0; Holm-significant positive 6/6 (p <= 0.004), none negative. (A's 0.03-on-4/6
  threshold, reported but not B's criterion: 1/6.)
- C (decision-aware OPE): PASS. Mean selective OPE error dec 0.198 < |g^| 0.208 and < ens_contrast 0.238 (none 0.289,
  MetaCFR-S 0.242, oracle 0.137); below ens_contrast on 5/6 (fails on liftpeg 0.124 vs 0.116); below |g^| on 4/6.
  Reported only: decision-error AUROC margin can +0.021, lift -0.012 (Holm-significant), liftpeg +0.007 (ns),
  pokecube +0.038, pullcube +0.021, square +0.033.
- Seeds 30–39 are now used. Reports: reports/final2.md; lines in results/final2.jsonl, meta_dev, proxy_dump, robot_eval.
- Paper updated: abstract, contributions, Sec 5 (second held-out paragraph), 5.2, 6, limitations, conclusion; trimmed
  duplicated text (conformal numbers stay in App. F, classifier numbers in Table tab:ope) to keep the main text on p. 9.

## A29. P-Accept acceptance estimate (huan 2026-12-21: "ok")
- Installed P-Accept (github.com/mikutyan4/P-Accept, branch feat/dev4.0, commit a6c76c2, MIT) into a separate venv
  /var/tmp/cfrisk/paccept-venv (created from qcpu's python; qcpu, drivers, CUDA untouched) with `pip install -e .`:
  pymupdf, pillow, numpy, scipy, scikit-learn, pandas, matplotlib, seaborn, requests, pyyaml, tqdm, openai, httpx.
- Run dir /var/tmp/cfrisk/paccept_run: candidate = paper/main.pdf (commit 872a894), target NeurIPS 2027, references =
  12 same-field NeurIPS 2025 accepted papers fetched by `p-accept search-peers` (bundled presets stop at 2025),
  standard protocol K=10, M=3, evaluator host:claude-opus-5-5 (isolated Claude Code subagents, no third-party API).
- The tool's own validation: ICLR 2025 held-out AUC 0.72; rejects vs posters differ by 3.3 pp on average. Its number
  is a third-party estimate, not a result of this project.
- Outcome: no P(Accept) produced. The runtime peer-tier sanity check failed twice (protocol guard, exit 2):
  run 1 Spotlight vs Poster concordance 1/16 pairs (Somers' D -0.88, p_lower 0.044); run 2, after clearing the
  14 Stage B cache records and rerunning with verified full reading (per-part verification codes, 14/14 correct),
  0/16 pairs (D -1.00, exact perm p_lower 0.022). The evaluator ranks the 2 reference spotlights below the posters,
  so the reference ranking is not trustworthy. huan (2026-12-21, option "1") chose to stop: no override flag
  (--allow-nonstandard-protocol) was used and no acceptance number is reported. Cache kept in ~/.cache/p-accept.

## A30. New compute node, data rebuilt (huan 2026-12-25: "使用rn04的gpu", then "你自己决定吧，帮我不断迭代")
- Session runs on rn00 (job 19816; its GPUs are fully used by WAV). Compute on rn04 inside job 19831 (4x L40S,
  32 CPU, ends 2027-01-01 06:08 CST) via `srun --jobid=19831 --overlap`. rn03's /var/tmp/cfrisk is gone.
- Re-downloaded the same approved assets (scripts/fetch_assets.py: RoboMimic lift/can/square ph+mh low_dim_v15,
  ManiSkill PullCube/PokeCube/LiftPegUpright RL demos + PPO ckpts) to rn04 /var/tmp/cfrisk. No installs.
- scripts/regen_pipeline.sh rebuilds data/queries/dumps/proxy/v3 with unchanged code and settings; result lines go
  to results/regen_*.jsonl. scripts/proxy_dump.py: result log path now settable (CFRISK_PROXY_LOG).
- GPU differs (L40S vs A6000), so numbers may differ in the last digits; checked against the originals before use.

## A31. Round-1 experiment support (dev only; no change to MetaCFR-S)
- models/world_model.py: fit_wm() + CFRISK_WM_VARIANT in {"" (default, identical to before), small, e3, frac25,
  steps5k}; robot_eval/proxy_dump/feat_v3 use it; WM checkpoints get the variant suffix.
- proxy_dump.py: e_oi now holds a proxy label for the model prediction T_O (||y_j - mu(z_i,a_j)||^2); before it
  duplicated e_rr and was unused.
- meta_dev.py: --target rr|oi, --log; variants lin_bce, lin_mse, raw_mlp, raw_lin (learned baselines), C2, C3v3
  (named copies of the frozen members). preds_eval.py: --dump, --target, --log.
- Plan and self-review: reports/iter_r1_plan.md.

## A32. Third held-out set, seeds 40-49 (decided autonomously under huan's 2026-12-25 "你自己决定吧")
- Purpose: test the round-1 claims (learned baselines, other estimator, world-model robustness) on fresh seeds.
- code/heldout_guard.py: seeds 40-49 need CFRISK_HELDOUT3=1; anything beyond data generation also needs code equal
  to tag `final-protocol-4`, created only after PROTOCOL_FINAL3.md. Seeds >= 50 refused.
- scripts/heldout3_data.sh generates collection + queries (twin outcomes) only, after dev seeds 5-9 are rebuilt
  (scripts/chain_r1.sh). No world model, feature, score or metric is computed on 40-49 before the tag.

## A33. Round-1 results on the rebuilt tune split (seeds 0-4; scripts/r1_meta.sh base; results/r1_meta.jsonl, r1_compare.jsonl)
- Rebuilt data reproduce the originals: C2 +0.0258 (orig +0.0254), C3v3 +0.0303 (+0.0304), base +0.0188 (+0.019),
  MetaCFR-S stack +0.0331 (+0.033), Holm-significant positive vs oracle-best on 6/6, nAURC 6/6, mean AUROC 0.866.
- Learned baselines trained the same cross-task way (same ten features, no target data), margin over oracle-best:
  base MLP on ranks +0.0188, logistic on ranks +0.0152, linear rank regression +0.0130, linear on raw log features
  +0.0162, MLP on raw log features +0.0146 (fails on Square -0.071). Linear models need lr 1e-2 and 10k steps to
  converge (at 3k steps/1e-3 logistic gave -0.026); set before comparing with MetaCFR-S.
  MetaCFR-S minus baseline: +0.014 (base, Holm+ 6/6), +0.018 (lin_bce, 6/6), +0.020 (lin_mse, 5/6), +0.019 (raw_mlp,
  4/6 positive, 1/6 negative), +0.017 (raw_lin, 6/6).
- In-task upper bound (train seeds 0-2 of the same task, test 3-4): base +0.040, C3v3 config +0.048.
- Other estimator (target = error of T_O; C2 uses T_O proxy labels): C2 +0.032, C3v3 +0.034, stack +0.037 (>=0.03 on
  5/6, Holm+ 6/6, nAURC 6/6, mean AUROC 0.872 vs oracle-best 0.835).
- World-model robustness (target task's world model differs; detector trained on default-WM source tasks,
  unchanged; single scores and labels recomputed with the variant WM): margin over oracle-best single score
  small (width 128) +0.026, e3 (3 members) +0.032, frac25 (25% data) +0.028, steps5k (5k steps) +0.028;
  Holm-significant positive on 6/6 tasks for every variant, nAURC 6/6. results/r1_compare.jsonl lines wm_*.

## A35. Exogenous actuation noise (round 2, dev seeds 0-4 only)
- Critique addressed: in the main benchmark the hidden disturbance is unobserved state (velocities, controller
  state); there is no exogenous noise. data/actnoise.py adds optional actuation noise eps ~ 0.2 N(0, I) per step of
  each executed chunk, a deterministic function of (demo, t), shared by the factual outcome and all twin outcomes
  of that transition (additive-noise SCM on the actuators). Default (unset) leaves every code path unchanged.
- collect.py / queries.py apply it when CFRISK_ACT_NOISE > 0; WM checkpoints get suffix _an<s>.
  scripts/noise_pipeline.sh builds data_an / queries_an / dump_an / dump_proxy_an / dump_v3_an; runs after the
  held-out-3 data (scripts/chain_r2.sh). sigma 0.2 chosen before any data (actions live in [-1, 1]).

## A36. New target tasks in the third held-out protocol
- Tool Hang, PickCube, PushCube, StackCube, RollBall (assets as approved in M9, re-downloaded by fetch_assets.py),
  seeds 40-44, data generated by scripts/heldout3_newtask_data.sh (data only, CFRISK_HELDOUT3=1) after the main
  held-out-3 data and before the noise data (scripts/chain_r2b.sh). meta_dev.py --new_targets: train on all six
  evaluation tasks, test on the listed tasks; compare_report.py --tasks.
- Threshold robustness (tune split, scripts/threshold_report.py, results/r1_threshold.jsonl): MetaCFR-S minus
  oracle-best (chosen per threshold) for the top 5/10/20/30% errors: +0.008 (5/6 tasks positive), +0.023 (6/6),
  +0.033 (6/6), +0.030 (6/6); Spearman with the error +0.040 (6/6). The gain shrinks for the most extreme 5%,
  for which no member was trained (C2's BCE uses the top 20%).

## A37. rn00 GPUs given to MetaCFR-S (huan 2026-12-26 via the CalVer-P session: "备份，卡给 MetaCFR-S")
- rn00 job 19816 (4x A6000, 32 CPU) ends 2026-12-28 16:13 CST; checked free (0% util, 1 MiB) before use.
- The actuation-noise dev pipeline (A35) runs entirely on rn00 (/var/tmp/cfrisk on rn00, assets re-fetched there);
  rn04 keeps held-out-3 and new-task data (chain_r2c.sh, noise step removed). Expected ~6 h, well before expiry.
  After it finishes, the dumps go to ~/cfrisk_data/an (home) as backup and for the detector runs.
- Not touched: /var/tmp/wav_research, ~/wav_research (CalVer-P backups).

## A34. Check split (seeds 5–9) on the rebuilt dev data, 2026-12-26 (logs/r1_meta_check.log, results/r1_compare.jsonl tag `check`)
- MetaCFR-S vs oracle-best single score: mean +0.0332, >=0.03 on 4/6 (Can +0.033, Lift +0.059, LiftPeg +0.038,
  PokeCube +0.020, PullCube +0.032, Square +0.017), Holm+ 6/6, nAURC 6/6; mean AUROC 0.872 vs 0.838. Members: C2
  +0.0273, C3v3 +0.0288. Same as the tune split (+0.0331).
- Learned baselines vs oracle-best: base +0.0220, lin_bce +0.0178, lin_mse +0.0154, raw_mlp +0.0173 (Square −0.066),
  raw_lin +0.0176. MetaCFR-S minus baseline: base +0.0112 (Holm+ 5/6; Square −0.002 is Holm-significant negative),
  lin_bce +0.0154 (5/6), lin_mse +0.0178 (5/6, 1 negative), raw_mlp +0.0159 (4/6, 1 negative), raw_lin +0.0156 (5/6).
  So the advantage over learned baselines is about +0.01 to +0.02 and is absent on Square.
- T_O target: MetaCFR-S-oi +0.0339, >=0.03 on 2/6, Holm+ 6/6.
- The in-task upper-bound runs (`--intask 1`) are defined for the tune split only and fail on `check` (empty training
  set); not a result.
- Consequence for PROTOCOL_FINAL3 criterion B, decided before any seeds 40–49 feature or score exists: the draft
  condition "no significant negative" would be decided by a −0.002 difference on Square. B is restated as mean
  margin over `base` >= 0.005 AND Holm-significant positive on >= 4/6; significant negatives are reported per task
  and do not enter the criterion.
- World-model variants on the check split (target only, detector unchanged): small +0.0277, e3 +0.0332, frac25
  +0.0279, steps5k +0.0294; each Holm+ 6/6, no negative, nAURC 6/6. All four would meet criterion D (mean >= 0.02).

## A38. Dev rehearsal of the held-out-3 scripts before the tag (2026-12-26)
- scripts/final3_pipeline.sh (SEEDS=9, default and `small` world model) and scripts/final3_score.sh (TR=0..8, TE=9)
  were run once on dev seed 9 to test the mechanics. The rehearsal dumps equal the dev dumps bit for bit
  (max abs difference 0 in X and e_rr); MetaCFR-S +0.034, vs base +0.014, T_O +0.036, `small` +0.027 on that one
  seed. Outputs are kept apart: results/reh_final3_*.jsonl, results/reh_compare.jsonl, logs/reh/. The rehearsal
  directories under /var/tmp/cfrisk (dump_final3*, preds/*_final) were deleted afterwards.
- For this, final3_pipeline.sh got the WMV override and final3_score.sh the TR/TE overrides; defaults unchanged.
- No world model, feature or score of seeds 40–49 existed at this point (data collection only).

## A39. External review (huan, 2026-12-26: 3/6 borderline reject) — response log
- Theory fixed in paper/main.tex: Prop 1 now conditions on the query and names the no-hidden-confounding assumption
  needed for delta = mu(z,a') − mu(z,a) (detectors do not rely on it); Prop 2 adds the sharp per-coordinate interval
  for arbitrary marginals (Hoeffding / Fréchet–Hoeffding) and drops the claim that the closed-form bounds are always
  attained; Prop 3 assumes continuous marginals and (iii) is now an existence statement with an explicit two-feature
  example (the old "no fixed function of raw features" was false, reviewer's one-feature counterexample).
- Text: removed the stale "Can only twin-label member" sentence (held-out 2: zero-label Can +0.017); introduction now
  quotes the per-task averages 65–81% as Figure 3 does (64–93% was the range over single files); abstract and Section 6
  no longer say "by about a third" and state the gain over |g_hat| (0.208 → 0.198) and the changed estimand.
- Cross-simulator transfer, tune split (scripts/aux/xsim_dev.sh, results/xsim_*.jsonl, `--train_tasks`): sources
  from the other simulator only (three tasks). RoboMimic → ManiSkill: LiftPeg +0.030, PokeCube +0.013, PullCube
  +0.022. ManiSkill → RoboMimic: Lift +0.050, Can −0.028, Square −0.009 (both Holm-significant negative). Mean
  +0.013 vs +0.033 for leave-one-task-out; `base` +0.006. So transfer across simulators is partial.
- Held-out-3 scoring (seeds 40–49) is paused (final3_chain.sh stopped by PID) so that further analyses asked by the
  review can be pre-registered before any score exists. The feature pipeline keeps running.
- h3 data: queries for pullcube seed 40 failed once (EOFError while trans.npz was being written); rerun by hand,
  log logs/h3_queries_fix_pullcube_s40.log.

## A40. Tree-ensemble baselines (review item; huan approved the install 2026-12-26)
- New env ~/envs/cfrisk-gbdt (python -m venv from the qcpu interpreter; qcpu itself untouched): scikit-learn 1.9.1,
  xgboost 3.2.0, lightgbm 4.7.0, catboost 1.2.10 (+ numpy 2.4.6, scipy). 1.5 GB.
- scripts/meta_dev.py --export writes the exact training/test arrays of a variant; scripts/gbdt_baseline.py fits
  XGBoost (regression, classification, pairwise ranking within files), LightGBM, CatBoost, random forest with fixed
  default hyper-parameters (no tuning). Driver scripts/aux/gbdt_dev.sh; results/gbdt*.jsonl, logs/gbdt_{tune,check}.log.
- Margin over the oracle-best single score, tune / check:
  base inputs (ten rank features, cross-task twin labels): xgb_reg +0.0220/+0.0240, xgb_cls +0.0210/+0.0232,
  xgb_rank +0.0235/+0.0256, cat_reg +0.0228/+0.0247, lgbm_reg +0.0221/+0.0243, rf +0.0225/+0.0249 (MLP base
  +0.0188/+0.0220). MetaCFR-S minus these: +0.008 to +0.012, Holm+ 5–6/6.
  Our members' inputs with XGBoost instead of the MLP: rank average of xgb_cls on MetaCFR-P data and xgb_reg on
  MetaCFR-C data +0.0322/+0.0339 (MetaCFR-S +0.0331/+0.0332). xgb_reg on MetaCFR-C inputs alone is level with
  MetaCFR-S (difference +0.0009/−0.0001; on check MetaCFR-S is significantly lower on 3 tasks, higher on 1).
- Reading: the gain over standard tabular learners comes from the inputs (per-coordinate features, file context)
  and not from the MLP or the two-member ensemble. The paper must say so.

## A41. Zero-twin-label members on the rebuilt dev data and under cross-simulator shift (tune split)
- huan 2026-12-26: "你不断修改论文，也可以修改方法，直到达到5分为止" (method changes allowed; judged on dev seeds, then
  frozen and scored once on seeds 40–49).
- Temporal proxy dumps for dev seeds 0–9 (scripts/aux/proxy_temp_dev.sh → /var/tmp/cfrisk/dump_proxy_temp{,_v3}).
- scripts/aux/zl_dev.sh (configs as frozen in PROTOCOL_FINAL2: ZL_v1v3, PXboth, PXtempwide; rank average = ZL):
  ZL +0.0265 (Can +0.002, Lift +0.060, LiftPeg +0.036, PokeCube +0.025, PullCube +0.024, Square +0.012; Holm+ 5/6).
  Leave-one-task-out members + ZL: +0.0321 (MetaCFR-S alone +0.0331). Cross-simulator members + ZL: +0.0247
  (cross-simulator members alone +0.0131, Can −0.028). So without same-simulator sources the twin-labelled members
  add nothing to ZL; with them they add about +0.007.

## A42. Negative result: proxy-validated stacking (tune split)
- `stack` in scripts/meta_dev.py: stage 1 = cross-system model (v1v3 + context) on twin-labelled sources; stage 2 =
  model trained only on the target's temporal proxy events with the stage-1 rank as an extra input.
  Leave-one-task-out sources: +0.0260 (C3v3 alone +0.0303; significantly worse on 3 tasks). Cross-simulator
  sources: +0.0233. Both equal ZL within 0.003: the proxy labels do not reward the stage-1 score. Not pursued.

## A43. Addendum F–H to PROTOCOL_FINAL3 and its rehearsal (2026-12-26)
- scripts/final3b_pipeline.sh, scripts/final3b_score.sh; code/heldout_guard.py accepts tag final-protocol-4 or -5 for
  seeds 40–49. Rehearsed on dev seed 9 (scripts/aux/reh3b.sh, dirs *_reh, outputs results/reh_final3b_*, logs/reh/;
  rehearsal dirs deleted): F +0.017, G +0.027, trees +0.023–0.025, trees on our arrays +0.034; the new-task path was
  rehearsed with Can as a stand-in target (+0.017).
- No seeds 40–49 score existed when the addendum was tagged.

## A44. Why proxy events work — diagnostic on dev seeds 0–9 (scripts/proxy_mechanism.py, results/proxy_mechanism.jsonl)
- For each task: AUROC of the nine single scores for the top 20% of the twin error vs of the proxy label (temporal /
  neighbour; raw and within state-distance quintiles). Spearman across scores between twin and stratified temporal
  proxy: Lift 0.87, Square 0.68, PullCube 0.90, PokeCube 0.83, LiftPeg 0.77, Can 0.02. Can is also where the
  zero-label members gain least (+0.002 tune, +0.016 check). The proxy label correlates with the state distance at
  0.62–0.83 (highest on Can and PokeCube), which is why the distance is given as a nuisance input.
- Check split (logs/xsim_zl_check.log): cross-simulator MetaCFR-S +0.0139 (Can −0.003, Square −0.007, none
  significant); ZL +0.0283 (Holm+ 6/6); leave-one-task-out members + ZL +0.0331.

## A45. Actuation-noise dev experiment (rn00, CFRISK_ACT_NOISE=0.2, seeds 0–4; A35/A37)
- Pipeline finished 05:44 CST Dec 26; dumps backed up to ~/cfrisk_data/an (588 MB: dump_an, dump_proxy_an, dump_v3_an).
- Leave-one-task-out within the noisy data (logs/an_meta_*.log, results/an_compare.jsonl): MetaCFR-S +0.0289 over the
  oracle-best single score, >=0.03 on 3/6, Holm+ 5/6 (Can +0.004 n.s.), nAURC 5/6; mean AUROC 0.874 vs 0.845; over
  `base` +0.0191 (Holm+ 6/6). With exogenous disturbances shared by factual and twin outcomes the result holds.

## A46. Third held-out set (seeds 40–49), scored once on 2026-12-26 (tags final-protocol-4 and -5)
Results copied from the worktrees: results/final3*.jsonl, logs/final3/. Six evaluation tasks, ten seeds.
- **A (replication, primary as PROTOCOL_FINAL): NOT MET.** Margin over the oracle-best single score: Can +0.028,
  Lift +0.056, LiftPeg +0.039, PokeCube +0.023, PullCube +0.032, Square +0.019; mean +0.0328; >= 0.03 on 3/6 (needs
  4/6; Can misses by 0.002). nAURC lower than every single score on 6/6. Secondary met: Holm+ 6/6, none negative.
  Mean AUROC 0.866 vs 0.833.
- **B (vs `base`): met.** +0.0124, Holm+ 5/6, Square −0.001 n.s. Other baselines: lin_bce +0.0157, lin_mse +0.0177,
  raw_mlp +0.0167 (2 significant negatives: LiftPeg, PokeCube), raw_lin +0.0156.
- **C (T_O target): met.** +0.0350, Holm+ 6/6.
- **D (world-model variants): met, 4/4.** small +0.0261, e3 +0.0314, frac25 +0.0294, steps5k +0.0282; each Holm+ 6/6.
- **F (cross-simulator): criterion met; expectation confirmed.** RoboMimic → ManiSkill: LiftPeg +0.026, PokeCube
  +0.013, PullCube +0.026 (mean +0.022, none negative). ManiSkill → RoboMimic: Lift +0.046, Can −0.014, Square
  −0.010, the last two Holm-significant negative. Mean over six +0.0147.
- **G (zero twin labels, six tasks): met.** +0.0265, Holm+ 5/6 (Can +0.007, Square +0.009), none negative. Cross-simulator
  members + zero-label members: +0.0255.
- **H (tree ensembles): met.** Trees on `base` arrays +0.0226 to +0.0252; MetaCFR-S minus each +0.0077 to +0.0103,
  Holm+ 5–6/6. Expectation confirmed: XGBoost on the two members' arrays +0.0331 (MetaCFR-S +0.0328); XGBoost on the
  MetaCFR-C arrays alone is level with MetaCFR-S (−0.0003; MetaCFR-S significantly lower on 4 tasks, higher on 1).
- E and G′ (five new tasks) pending: data collection running.

## A47. Method iteration after held-out 3 (huan 2026-12-26: iterate on seeds 0–9; seeds 50–59 usable once under five rules, see A48 when frozen)
- Rules for seeds 50–59 (huan, verbatim intent): only after method, baselines and criteria are final and tagged; if it
  fails no further seeds; criterion A unchanged; vs learned baselines mean >= 0.010 and positive on >= 5/6 against the
  strongest basic-feature baseline (trees count), selected on seeds 0–9; XGBoost on our improved inputs and labels rerun
  and reported separately whatever the outcome; 50–59 is confirmation on the old tasks only.
- Negative (tune): zero-label scores as input features of the cross-system detector (`C3zl`, scripts/aux/zlfeat_dev.sh):
  +0.0303, identical to MetaCFR-C (+0.0000); XGBoost on the same arrays +0.0311 (−0.0011 vs without). The zero-label
  scores carry no information beyond the per-coordinate features. Cross-simulator +0.0107.

## A48. Method iteration, round 1 on seeds 0–9 (2026-12-26): interaction-surrogate features and mixed ensembles
- v4 features (scripts/feat_v4.py → dump_v4): variance of the predicted action effect under Gaussian state
  perturbations (0.1 and 0.5 of the increment scale; sum and max over coordinates), its change when the previous
  logged state is used, and the ratio to the effect size. Single-score AUROC 0.69–0.80 (below ens_contrast on every
  task). In the detector they are redundant: MetaCFR-C + v4 (`C3v4`, ctx=2) +0.0288 tune / check −0.0021 vs
  MetaCFR-C; XGBoost on the same arrays +0.0326 / +0.0351 (+0.0003 / +0.0017 vs without v4).
- Mixed ensembles (rank average; tune / check): MetaCFR-S +0.0331 / +0.0332; ens4 = MetaCFR-P, MetaCFR-C, XGBoost on
  each member's arrays: +0.0343 / +0.0352; ens6 = ens4 + C3v4 + XGBoost on the v4 arrays: +0.0361 / +0.0365, >= 0.03
  on 3/6 / 4/6; minus xgb_rank (strongest basic-feature baseline on both splits) +0.0126 / +0.0110, positive on 6/6
  / 5/6 (Square +0.005 / +0.000). XGBoost on the v4 arrays alone is within 0.002 of ens6 on check.
- Reading: the feature set is saturated for cross-task learning (in-task twin training reaches +0.048); gains so far
  come from ensembling (+0.003). Next lever to test: more twin-labelled source tasks with the per-coordinate features.

## A49. Third held-out set, five new target tasks (seeds 40–44), scored once 2026-12-26 15:51 CST
- **E (MetaCFR-S trained on dev seeds 0–9 of the six evaluation tasks): met.** Margin over the oracle-best single
  score: Tool Hang +0.019, PickCube +0.013, PushCube +0.052, StackCube +0.030, RollBall +0.024; mean +0.0275; Holm+
  5/5, none negative (criterion: mean >= 0.02, Holm+ >= 3/5, no negative). Mean AUROC 0.818 vs 0.791. Over `base`
  trained the same way: +0.0140, Holm+ 5/5. Members: MetaCFR-P +0.016, MetaCFR-C +0.029.
- **G′ (zero twin labels): met.** +0.023, +0.010, +0.027, +0.030, +0.017; mean +0.0215; Holm+ 5/5 (criterion: mean
  >= 0.015, Holm+ >= 3/5, no negative).
- Caveat for the paper: these tasks were never evaluation targets and no zero-label model ever saw them, but their
  dev seeds 0–9 had served as extra training tasks in one abandoned development variant (M9); the features and
  members were designed on the six evaluation tasks only.
- No query file failed (0 EOFError); repair step ran.

## A50. Path 2 (huan 2026-12-27: "两条路都试一下"): decision-aware detectors with gain-ensemble features, dev seeds only
- scripts/dec_dump2.py (dump_dec2 on rn04, seeds 0–9): the old decision inputs (v1+v3, |g^|, c(y_obs)) plus six factual
  features from the ensemble members' gains: ens_g_std, |g^|/ens_g_std, sign disagreement, |g^ − g^_OI|, predicted cost
  after a′, logged residual projected on the cost gradient. All new single scores join the hindsight baseline list.
- scripts/dec_dev2.py (LOTO, XGBoost fixed defaults; logs/dec_dev2_{tune,check}.log, results/dec_dev2.jsonl):
  - Decision-error AUROC (top 20% of |g^ − g|): old inputs 0.807 / 0.811, new inputs 0.829 / 0.832 (tune / check);
    margin over the best single score incl. the new ones: +0.008 / +0.010 (old) → +0.031 / +0.030 (new).
  - Selective OPE error (keep 0.5..1.0): none 0.296 / 0.310, |g^| 0.214 / 0.222, old 0.212 / 0.219, new 0.209 / 0.217,
    oracle 0.142 / 0.148. Better detection does NOT translate into better selective OPE; vs |g^| the gain stays ~2%.
  - Harm-constrained adoption (max realised gain at harmful rate ≤ B): margin on g^ 0.0542 / 0.0538 at B=0.02,
    learned adopt rule with new inputs 0.0550 / 0.0540; at B=0.06 0.0585 → 0.0634 / 0.0586 → 0.0622 (+6–8%). Per task
    mixed (Can clearly worse at B=0.02: 0.015 vs 0.025). A margin on the model-prediction gain g^_OI is as good
    (0.0578 / 0.0568 at B=0.02) — no learned rule needed for that.
- scripts/dec_corr.py: cross-task correction of the gain itself (target g / std_file(g^), signed inputs). OPE error on
  ALL states (no filtering): residual reuse 0.296 / 0.310, model prediction 0.284 / 0.304, corrected 0.202 / 0.209
  (−32%); large on Can (0.42 → 0.18) and Square (0.46 → 0.18 / 0.49 → 0.21), Lift 0.30 → 0.22; LiftPeg and PokeCube
  about equal; PullCube worse (0.12 → 0.18 / 0.18), where T_O alone gives 0.05. Per-query RMSE 1.14 → 1.05. As an
  adoption score the corrected gain is not better than g^ (0.052 vs 0.054).
- Reading: (i) the gain-ensemble features are a real improvement for ranking decision errors; (ii) filtering by risk
  remains a weak lever for OPE; (iii) correcting the estimate across tasks removes a third of the OPE error at full
  coverage but hurts on one task; a factual rule that decides when to correct (or a shrinkage towards g^) is the
  open step. Nothing here touches held-out seeds.

## A51. Path 2b: cross-task correction of the predicted gain, dev seeds only (2026-12-27)
- Goal: an estimate with lower OPE error on ALL states (no filtering). Target g / std_file(g^); inputs: within-file
  ranks of the dump_dec2 features plus g^/s, g^_OI/s, clipped t-statistic; LOTO; XGBoost fixed defaults.
- Squared loss (dec_corr.py): mean OPE error 0.296 → 0.202 (tune), 0.310 → 0.209 (check), but PullCube gets worse than
  residual reuse (0.12 → 0.18): the correction has the right sign and about twice the right size on the ManiSkill tasks.
- Tried to fix this without the target task, all on tune first (dec_corr2..5.py, results/dec_dev2.jsonl):
  - averaging g^ and the correction (lam = 0.5): 0.216 / 0.225, better than g^ on 6/6, but lam was read off tune;
  - lam chosen by an inner leave-one-task-out on the source tasks: picks 1.0 for the ManiSkill targets, 0.235 / 0.257,
    PullCube still worse (negative);
  - shrinkage from the disagreement of leave-one-source-out models (James–Stein style, median, min): the sub-models
    agree on the over-correction, no fix (negative);
  - file-level context means as inputs: 0.284, worse (100 training files; negative); a linear map of g^, g^_OI: 0.325
    (negative: the features are needed);
  - shallower trees / fewer rounds / L2 / min_child_weight: no fix;
  - robust loss (pseudo-Huber, default slope; also MAE): 0.186 (tune) with no task worse than g^.
- Candidate fixed after tune: pseudo-Huber, default slope, no shrinkage (scripts/dec_corr_huber.py). Tune / check:
  - mean OPE error: residual reuse 0.296 / 0.310, model prediction 0.284 / 0.304, corrected 0.186 / 0.193 (−37 / −38%);
  - per task (check; paired t over 5 seeds): Can 0.419 → 0.124 (p 1.5e-5), Square 0.487 → 0.197 (p 4e-6), LiftPeg
    0.125 → 0.061 (p 0.01), Lift 0.358 → 0.311 (n.s.), PullCube 0.122 → 0.112 (n.s.), PokeCube 0.348 → 0.354 (n.s.);
  - against the model prediction T_O: better on Can, Square (significant), LiftPeg (p 0.056); worse on PokeCube
    (0.354 vs 0.314, p 0.049) and PullCube (0.112 vs 0.054, p 0.003);
  - per-query RMSE / s: 1.13 → 1.01 (lower on 5/6, Lift higher 0.55 → 0.59).
- Where the gain comes from: uniform and flip families on Can and Square, where the world model's gain is far off
  (Can uniform: g^ −1.92 vs true −0.36). On the ManiSkill tasks the bias of g^ is small and T_O is already close.
- Limits: dev seeds, same six tasks used to pick the loss; 5 seeds per split; no held-out test. Next test with the
  candidate frozen: the five extra tasks' dev seeds (never used for any decision experiment) once their data exist.

## A52. Task-level test of the frozen Huber gain correction on five unseen tasks (dev seeds 0–4; 2026-12-27)
- scripts/dec_corr_extra.py: model trained on the six evaluation tasks (dev seeds 0–9), applied once to Tool Hang,
  PickCube, PushCube, StackCube, RollBall (dump_dec2x; never used in a decision experiment; loss fixed in A51 before).
- OPE error on all states: residual reuse 0.251, model prediction 0.259, corrected 0.164 (−35%). Per task (paired t over
  5 seeds): Tool Hang 0.449 → 0.235 (p 5e-4), PickCube 0.373 → 0.167 (p 0.001), StackCube 0.225 → 0.126 (p 4e-4),
  PushCube 0.150 → 0.120 (n.s.), RollBall 0.060 → 0.173 (significantly WORSE, p 5e-5; flip family 0.07 → 0.43).
  Against T_O: lower on four tasks (p < 0.05 on three), worse on RollBall. Per-query RMSE lower on 5/5 (1.69 → 1.58).
- Reading: the correction transfers to unseen tasks; it fails where the uncorrected estimate is already accurate.

## A53. Path 1: more source tasks for the error-ranking detector (tune seeds; negative)
- scripts/aux/xsrc_dev.sh, variants C2x / C3v3x (five extra tasks' dev seeds added: ten source tasks per target).
- MetaCFR-S with ten sources +0.0331 over the oracle-best single score, the same as with five (+0.0331); Can drops to
  +0.012. xgb_rank on base features also gains from the extra sources (+0.0235 → +0.0280), so the gap to the fairly
  trained baseline shrinks to +0.0051 (+0.0096 against xgb_rank with five sources). ens4 with ten sources +0.0354,
  +0.0074 over xgb_rank with ten sources. No scaling effect with the number of source tasks; path 1 is closed.

## A54. Gain correction, leave-one-task-out over eleven tasks (ten source tasks each; dev seeds 0–4)
- scripts/dec_corr_loto11.py, same frozen settings (A51). Mean OPE error on all states over the eleven tasks: residual
  reuse 0.276, model prediction 0.273, corrected 0.161 (−42%); per-query RMSE 1.39 → 1.26 (lower on 10/11, Lift higher).
- The six evaluation tasks improve with ten sources instead of five: 0.186 → 0.168; PokeCube 0.332 → 0.235 (now
  significantly below residual reuse and T_O); PullCube 0.117 → 0.104 (n.s. vs residual reuse, still above T_O 0.053).
- Lower than residual reuse on 10/11 tasks (p < 0.05 on 7); RollBall stays significantly worse (0.060 → 0.146).
- Unlike the error-ranking detector (A53), the correction does gain from more source tasks.

## A55. Gain correction: ablations, baselines, and a simpler candidate (dev seeds; 2026-12-27)
- scripts/dec_corr_abl.py, LOTO over eleven tasks (seeds 0–4), Huber XGBoost as in A51. Mean OPE error on all states
  (residual reuse 0.276, model prediction 0.273):
  full (all rank features + signed inputs) 0.161; signed inputs only (g^/s, g^_OI/s, t-statistic) 0.194;
  ten base features + g^/s 0.234; v1+v3 without gain-ensemble features 0.222; full without v3 0.164.
  → Most of the improvement is a learned nonlinear shrinkage of the two estimates; the gain-ensemble features add the
  rest; the per-coordinate v3 features add nothing here.
- RollBall diagnosis: residual reuse is nearly unbiased there (flip: g −1.21, g^ −1.28) and the correction shrinks it
  (−0.84). Within-file ranks carry no information about how reliable the model is in absolute terms.
- Scale-free per-query ratios (log): ens_contrast/contrast_norm, robs/contrast_norm, |g^−g^_OI|/|g^|, |g^|/c(y_obs),
  ens_g_std/c(y_obs), ens_pred/contrast_norm, sig2_ap/contrast_norm, ens_g_std/s, c(y_obs)/s.
  full + ratios 0.152; gain features + signed + ratios 0.154; **signed + ratios (no rank feature at all) 0.143**, with
  no task above residual reuse (RollBall 0.057 vs 0.060; worst case vs T_O: PullCube 0.083 vs 0.053).
- Candidate from here on ("signed_ratio": 3 signed inputs + 9 ratios, Huber XGBoost, fixed defaults). It was selected
  on the tune seeds of all eleven tasks, so this number is optimistic. Checks:
  - six evaluation tasks, check seeds 5–9, five source tasks (logs/dec_corr_abl_check6.log): 0.310 → 0.160 (full 0.193,
    signed 0.217); below residual reuse on 5/6; PokeCube 0.371 vs 0.348 (worse, as with five sources on tune: 0.332).
  - pending: seeds 5–9 of the five extra tasks are being generated on rn00 (started 03:32 CST Dec 27) for an
    eleven-task check split.

## A56. Candidate gain correction (signed_ratio): all metrics and simple baselines, eleven tasks, tune seeds
- logs/gain_corr_tune11.log (scripts/dec_corr_abl.py --sets signed_ratio signed base). Baselines added: average of the
  two estimates (avg), cross-task linear map of g^/s and g^_OI/s (lin).
- OPE error on all states: residual reuse 0.276, T_O 0.273, avg 0.253, lin 0.291, base features 0.234, signed-only
  0.194, candidate 0.143. Candidate lower than signed-only on 10/11 (p<0.05 on 8), than base on 9/11 (8).
- Per-query RMSE / s: 1.389 → 1.274 (lower than residual reuse on 11/11; T_O 2.27, avg 1.59, signed 1.31).
- Adoption (max realised gain / s at harmful rate ≤ 2%): residual reuse 0.0654, T_O 0.0667, avg 0.0742, lin 0.0737,
  signed 0.0744, candidate 0.0761; at ≤ 6%: 0.0760, 0.0845, avg 0.0898, candidate 0.0887. So for adoption decisions
  the candidate is +16% over residual reuse but NOT better than simply averaging the two estimates. The claim of the
  correction is about value estimates (bias and per-query error), not about adoption decisions.

## A57. Eleven-task check split (seeds 5–9) and K2 opponent; method and baselines final (2026-12-27)
- scripts/gain_final4.py --train_seeds 5..9, test = dev dumps seeds 5–9 (LOTO, ten source tasks; logs/final4_check11.log,
  results/final4_rehearsal.jsonl). The same script on seeds 0–4 reproduces A56 exactly (0.2757 → 0.1427).
- Check: OPE error residual reuse 0.307, T_O 0.345, avg 0.288, lin 0.301, base 0.258, signed 0.222, method 0.169,
  MLP on the method's inputs 0.175 (tune: 0.138 vs 0.143: the learner does not matter).
  vs residual reuse: ratio 0.549, lower on 10/11 (Holm 10), higher on RollBall by 0.006 (n.s.);
  vs signed: ratio 0.760, lower on 10/11 (Holm 7; PullCube Holm-higher by 0.012); vs T_O: 0.490, 10/11; vs avg: 0.586.
  RMSE/s lower on 11/11 (2.014 → 1.906). Adoption at harm <= 2%: 0.0758 vs avg 0.0763 (no advantage, as on tune).
  All four criteria of PROTOCOL_FINAL4 would be met on both development splits. Development seeds, not evidence.
- Strongest simple baseline on seeds 0–9: `signed` (0.194 tune, 0.222 check) → K2 opponent = signed.
- Pipeline rehearsal on dev seed 9 was not run (blocked by auto mode, not approved); the pipeline's steps are the
  scripts used in development, only the outer loop is new (bash -n passes). Risk accepted and stated to huan.

## A58. Number of source tasks (tune seeds; scripts/gain_scaling.py, results/gain_scaling.jsonl)
- Mean OPE error over eleven targets, five random source subsets each: 1 source 0.292 (above residual reuse 0.276;
  below it on 4/11 targets), 2: 0.235 (9/11), 4: 0.176 (11/11), 6: 0.152, 8: 0.152, 10: 0.143.

## A59. Three new tasks with our own PPO experts (after the method was fixed)
- No released pd_ee_delta_pose checkpoint exists for further 7-D Panda tasks (HF listing; PushT is 6-D, StackPyramid /
  PlugCharger have sparse rewards only, others need new assets). scripts/ppo_train.py (ManiSkill PPO baseline, GPU sim,
  rn05): PlaceSphere-v1 30M steps success_once 0.955; PullCubeTool-v1 50M steps 0.985; PegInsertionSide-v1 60M steps
  about 0.13–0.15 (a weak behaviour policy; kept and labelled as such). Checkpoints backed up to ~/cfrisk_data/ppo_new.
- Replay test (tests/replay_test.py, 100 states each): pass for all three (results/replay_new.jsonl).
- These tasks were added after the input set and all settings were fixed (A55); they are for a new-task test on
  development-style seeds and are not part of PROTOCOL_FINAL4.

## A60. Gain correction under exogenous actuation noise (dev; logs/gain_noise.log)
- Corrector trained on the clean data of the other ten tasks (seeds 0–4), applied to the noisy target (sigma 0.2,
  six tasks). Method minus residual reuse: Can −0.306, Lift −0.268, Square −0.252, LiftPeg −0.040, PokeCube +0.002,
  PullCube +0.075 (worse). Mixed: large gains on RoboMimic, none or negative on two ManiSkill tasks.

## A61. Fourth held-out set: run log and deviations (recorded before any scoring)
- Tag final-protocol-6 (commit 06d8b21) created 2026-12-27 11:16 CST after the eleven-task check (A57). Pipelines
  started 11:17 from worktrees at the tag: ~/cfrisk_final4 (rn04, six tasks 50–54), ~/cfrisk_final4_rn00 (rn00, six
  tasks 55–59), ~/cfrisk_final4_rn05 (rn05, extra tasks 50–54). World models on rn00 are fit on A6000, elsewhere on
  L40S (last-digit differences possible, as noted for earlier sets).
- **Deviation 1 (15:25, before any score exists):** the tagged pipeline calls scripts/proxy_dump.py only for the six
  evaluation tasks, but that script is also what saves the world-model checkpoint loaded by scripts/dec_dump2.py, so
  feat_v3.py and dec_dump2.py failed with FileNotFoundError on every extra-task unit (rn05). In development proxy_dump.py had run for
  the extra tasks as well. Fix without code change: ~/cfrisk_data/final4/fix_extras_rn05.sh runs the same tagged
  proxy_dump.py, feat_v3.py and dec_dump2.py for the extra tasks, after the pipeline has finished each unit, with the pipeline's environment variables. This is the bug the
  skipped pipeline rehearsal would have caught. No held-out feature or outcome was inspected.
- Data complete 17:23 CST Dec 27 (rn04 30 units, rn00 30, rn05 25 + fix); no Traceback on the six tasks; dumps of
  rn00 / rn05 copied to rn04 (340 files in dump_dec2_final4). Scored once, 17:32–18:0x, in ~/cfrisk_final4 at the tag.
- **Gain correction (logs/final4/report_gain.log, results/final4_gain.jsonl). All four criteria MET.**
  OPE error, mean over eleven tasks: residual reuse 0.2706, T_O 0.3723, avg 0.2960, lin 0.2936, base 0.2298, signed
  0.1855, method 0.1388, MLP on the method's inputs 0.1619.
  - K1: ratio to residual reuse 0.513 (<= 0.75); lower on 10/11 (Holm-significant on 9); Holm-higher on 0. RollBall
    +0.002 (0.056 → 0.057).
  - K2 (opponent signed): ratio 0.748 (<= 0.85); lower on 8/11 (Holm 7); Holm-higher on 1 (PullCube 0.058 → 0.077);
    LiftPeg +0.003, PushCube +0.001.
  - K3: ratio to T_O 0.373 and to avg 0.469 (<= 0.75); lower than T_O on 10/11 (PullCube 0.077 vs 0.056, Holm-higher).
    The T_O mean is dominated by Tool Hang (1.653).
  - K4: RMSE/s lower than residual reuse on 11/11 (1.4175 → 1.3114; Lift 0.557 → 0.556).
  - Per task (residual reuse → method): Can 0.402 → 0.160, Lift 0.319 → 0.146, LiftPeg 0.125 → 0.041, PokeCube 0.329 →
    0.242, PullCube 0.125 → 0.077, Square 0.454 → 0.179, Tool Hang 0.429 → 0.267, PickCube 0.355 → 0.126, PushCube
    0.147 → 0.082, StackCube 0.236 → 0.148, RollBall 0.056 → 0.057.
  - Reported, no criterion: adoption gain at harm <= 2%: residual reuse 0.0665, avg 0.0751, signed 0.0755, method 0.0768;
    at <= 6%: 0.0775, avg 0.0907, method 0.0898 (no advantage over averaging). MLP on the method's inputs is worse
    than XGBoost here (0.162 vs 0.139; on dev seeds they were equal), still below every simple baseline.
  - K1 and K2 are both met → the correction may be written as the main conclusion (huan's condition). Scope: new seeds
    of these eleven tasks, not new tasks.
- **Ranking detector, six tasks, seeds 50–59 (logs/final4/report_rank.log), huan's rules 2–4:**
  - Criterion A MET: margins Can +0.033, Lift +0.057, LiftPeg +0.034, PokeCube +0.025, PullCube +0.034, Square +0.023
    (>= 0.03 on 4/6), nAURC 6/6, Holm+ 6/6; mean +0.0343, AUROC 0.866 vs 0.832.
  - Rule 3 NOT MET: MetaCFR-S minus xgb_rank on base features +0.0081 (< 0.010), positive on 6/6 (Holm+ 6/6).
  - Rule 4: XGBoost on both members' inputs +0.0337 (>= 0.03 on 4/6); XGBoost on MetaCFR-C inputs is 0.0009 below
    MetaCFR-S on average and Holm-significantly better on 4 tasks (worse on 1).
- Seeds 50–59 are now used. No further seeds will be opened.

## A62. New-task test of the frozen corrector (plan, fixed before any dump of the new tasks exists)
- Tasks PlaceSphere, PullCubeTool (and PegInsertionSide if its long PPO run gives a usable behaviour policy), dev-style
  seeds 0–9, data via scripts/regen_new3.sh on rn05. The corrector is trained once on all eleven tasks (dev seeds 0–9)
  with the frozen inputs and settings and applied once; reported whatever the outcome. No criterion was registered.

## A63. Other world models of the target (dev seeds 0–4; scripts/aux/dec2_wmvar.sh, results/gain_wmvar.jsonl)
- Corrector trained on the default world models of the other ten tasks, target world model replaced (six evaluation
  tasks; extras unchanged). Mean OPE error over the six tasks, residual reuse → method (default 0.296 → 0.148):
  small network 0.310 → 0.155 (lower on 4/6: LiftPeg +0.003, PokeCube +0.023 above residual reuse), three members
  0.329 → 0.197 (6/6), 25% of the data 0.345 → 0.193 (6/6), 5k steps 0.283 → 0.152 (6/6). Ratios 0.50–0.60.

## A64/A65. Baselines added after the held-out scoring (dev seeds only; scripts/gain_baselines2.py)
- nn1/nn5: matching estimator without a world model (scripts/gain_nn.py). pc_*: target-only proxy calibration, fitted
  on the target's own neighbour-proxy events (scripts/gain_pcal_dump.py; no twin outcome): additive shift, linear map,
  XGBoost on the three signed inputs.
- Check split (train 0–4, test 5–9), mean OPE error over eleven tasks: residual reuse 0.307, T_O 0.345, nn1 0.636, nn5
  0.592, pc_shift 0.438, pc_lin 0.478, pc_xgb 0.444, method 0.172 (lower than every one of these on 11/11).
  Tune split (train 5–9, test 0–4): see logs/gain_baselines2_tune.log. Proxy calibration is worse than no correction
  on average (it helps on PickCube / StackCube, fails badly on Can 1.8 and RollBall 0.33): the neighbour's increment is
  not the twin outcome. Note: the method value differs from A57 (0.169) in the third digit because A57 trained on 5–9
  and tested on 5–9 files of other tasks; here training uses seeds 0–4.

## A66. Exploratory variants and intervals (dev seeds; scripts/gain_explore.py; no held-out seeds remain)
- Extra inputs: matching-estimator gains (+nn) 0.172 → 0.171 (check), 0.142 → 0.137 (tune); proxy-calibration
  prediction (+pc) 0.179 / 0.144; both 0.177 / 0.143. No variant is clearly better; the frozen corrector stays.
- Cross-task quantile regression (5%, 95%) on the method's inputs: coverage of the nominal 90% interval on the
  held-out task, mean over eleven tasks 0.887 (check) / 0.888 (tune); per task 0.83 (Can) to 0.95 (Lift); mean width 2.2 s.

## A67. Descriptive breakdown of the frozen predictions on seeds 50–59 (scripts/gain_describe.py)
- Computed after the single scoring; same model, inputs and training data; reproduces 0.2706 → 0.1388 exactly. No
  criterion, no selection. By family (mean over tasks, residual reuse → method): support 0.066 → 0.039, local 0.039 →
  0.026, uniform 0.507 → 0.236, flip 0.470 → 0.254. RollBall flip 0.056 → 0.192 (worse), Lift support 0.009 → 0.102 (worse).
- Used for Figure (calibration curve, families) in the paper.

## A68. Limits of transfer for the frozen corrector (dev: train 0–4, test 5–9; scripts/gain_xsim.py, gain_xsim_diag.py)
- Mean OPE error over eleven targets: residual reuse 0.307; ten other tasks 0.172; sources from the SAME simulator only
  0.173; sources from the OTHER simulator only **0.346 (worse than residual reuse)**. RoboMimic targets with ManiSkill
  sources 0.399 (rr 0.502, LOTO 0.278); ManiSkill targets with RoboMimic sources 0.316 (rr 0.196, LOTO 0.111).
  Worse than residual reuse on LiftPeg, PokeCube, PickCube, PushCube, StackCube, RollBall; no gain on Can, Square.
  The failure sits in the uniform and flip families. No input subset repairs it (signed only 0.381, without s-ratios
  0.347, without cost ratios 0.392, without g^_O 0.343); extra inputs (+nn 0.371, +pc 0.344) do not either.
  → The correction transfers across tasks of a simulator family, not across the two families. Must be in the paper.
- Label efficiency (ten other tasks): 10% of the source queries 0.172, 1% (23k queries) 0.175, 0.1% (2.4k) 0.184;
  one source seed 0.173. The number of tasks matters, not the number of twin outcomes.

## A69. Structured corrector (exploratory; scripts/gain_gate.py)
- Output constrained to w1(x) g^ + w2(x) g^_O with softmax weights (shrinkage only): LOTO 0.224 (unconstrained MLP
  0.173, trees 0.172), other-simulator sources 0.374 (unconstrained MLP 0.343). Negative; dropped.

## A62 (outcome, 2026-12-27; scripts/gain_newtask.py, results/gain_newtask.jsonl; run once)
- Data: PlaceSphere, PullCubeTool, seeds 0–9 (rn05; scripts/aux/dec2_new.sh → dump_dec2n, backup ~/cfrisk_data/dump_dec2n).
  Corrector trained once on all eleven tasks (dev seeds 0–9, 440 files), frozen inputs/settings, applied once.
- OPE error, residual reuse → method: PlaceSphere 0.166 → 0.145 (10/10 seeds lower, p 2e-6); PullCubeTool 0.154 → 0.041
  (10/10, p 2e-7). Other estimates: model prediction 0.256 / 0.104, average 0.208 / 0.104, trees on signed inputs
  0.217 / 0.066 (method lower on 10/10 and 8/10 seeds, p 3e-12 and 0.015). RMSE/s 1.286 → 1.186, 1.288 → 1.220.
- By family (rr → method): PlaceSphere support 0.013 → 0.009, local 0.134 → 0.120, uniform 0.298 → 0.276, flip
  0.217 → 0.176; PullCubeTool 0.063 → 0.008, 0.083 → 0.061, 0.177 → 0.042, 0.293 → 0.053.
- Limits: two tasks, both ManiSkill (five source tasks share the simulator); no criterion registered; the PlaceSphere
  gain is small. PegInsertionSide not included (behaviour policy not yet usable).
- PegInsertionSide added (2026-12-27 22:45; behaviour ckpt best success_once 0.47 at 88M PPO steps, backups in
  ~/cfrisk_data/ppo_new; scripts/aux/dec2_newp.sh; gain_newtask.py peginsert, run once): rr 0.168 → method 0.098
  (10/10 seeds, p 1e-12); model prediction 0.164, average 0.157, trees on signed inputs 0.100 (method lower on 7/10
  seeds, p 0.18 → tie). Families rr → method: support 0.027 → 0.046 (worse), local 0.039 → 0.032, uniform
  0.329 → 0.182, flip 0.278 → 0.133. RMSE/s 1.100 → 1.056.

## A70. Review points W1–W3 (2026-12-28; dev check split, train 0–4 / test 5–9, LOTO; scripts/gain_decide.py, no criterion)
- Action selection (pick the best of the four alternatives of an event if its estimated gain > 0, else keep the logged
  action; realised true gain / s): oracle 0.260; residual reuse 0.059, model prediction 0.085, average 0.085, trees on
  signed inputs 0.095, method 0.097. Harmful picks: 0.236, 0.221, 0.222, 0.189, 0.188. Method above rr 11/11 tasks,
  above goi 9/11, above avg 9/11, above signed 7/11 (tie). On Square every estimator realises a negative gain.
- Mixed sources (other simulator + k same-simulator tasks, ≤4 random subsets): k=0 0.346, k=1 0.241, k=2 0.212,
  k=3 0.180 (rr 0.307, all ten 0.172). Same-simulator tasks alone: 0.219, 0.194, 0.187 → other-simulator tasks add
  little either way (hurt at k=1, help slightly at k=3).
- From A67 (held-out): relative improvement by family 41% / 33% / 53% / 46%; 92% of the absolute improvement from
  uniform + flip; per-query RMSE −7.5%. Stated in abstract, Sec. 5.4 and limitations.

## A72. Third simulator family: Meta-World (protocol written 2026-12-28, before any Meta-World data existed)
- Install approved by the user 2026-12-28: new venv ~/envs/cfrisk-mw, metaworld 3.1.2 (+ mujoco 3.3.0, gymnasium 1.4.0).
- 50 Sawyer tasks (goal-observable variants), scripted experts + action noise sigma {0,.1,.25,.5,1}, 100 episodes each,
  120 steps, chunks of 4 steps; observation = 18 current-frame dims; 4-D actions stored zero-padded to 7-D so the frozen
  GPU pipeline runs unchanged; twin outcomes by exact snapshot restore (replay check stored per unit). Seeds 0–4.
  envs/metaworld_env.py, data/collect_mw.py. Goal/cost, families, split and event RNGs as for the other simulators.
- Task split fixed by RandomState(20261228) in data/mw_split.json: 25 MW-dev tasks, 25 MW-held-out tasks.
  MW-dev: any analysis and method change allowed. MW-held-out: no dump containing true gains is produced until the
  method and criteria for it are frozen; then scored once.
- First run on MW-dev with the corrector unchanged (inputs/settings of final-protocol-6), all reported whatever the
  outcome: (a) sources = the eleven RoboMimic/ManiSkill tasks → MW-dev targets (new family, zero-shot);
  (b) leave-one-task-out inside MW-dev; (c) as (b) plus the eleven; (d) RoboMimic / ManiSkill targets with sources from
  the other simulator plus MW-dev (does a second source family repair the cross-simulator failure of A68?);
  (e) error against the number of MW source tasks.

## A72 (first results, 2026-12-28; MW-dev only, corrector unchanged; scripts/gain_mw.py, results/gain_mw.jsonl)
- Data: 250 units, replay check exactly 0 on all. Frozen GPU pipeline unchanged; 500 MW-dev dump files (none for MW-held-out).
- Scale note: two tasks (DoorLock 2.07, PlateSlide 1.51) dominate the mean error of residual reuse (0.175); gripper
  dimension with tiny behaviour variance dominates the cost there. Definitions left unchanged; means given with and
  without the two tasks.
- (a) zero-shot from the eleven tasks: 0.206 against residual reuse 0.175, lower on 4/25 → FAILS (without the two
  tasks 0.047 vs 0.035).
- (b) LOTO inside MW-dev (24 sources): 0.175 → 0.087 (ratio 0.49; median per-task ratio 0.47; lower on 19/25; below model
  prediction 21, below average 21); without the two tasks 0.035 → 0.022. Per-query RMSE/s 0.990 → 0.761, lower on 24/25.
  Trees on signed inputs 0.138 (method lower on 14/25). Families rr → method: support 0.009 → 0.004, local
  0.004 → 0.002, uniform 0.075 → 0.064, flip 0.614 → 0.277.
- (c) 24 MW + eleven: 0.091 (lower than rr on 20/25): adding the other families neither helps nor hurts much here.
- (d) RoboMimic/ManiSkill targets (check split): other simulator 0.346; other + MW-dev 0.370; MW-dev only 0.371;
  same simulator 0.173; same + MW-dev 0.236; all ten + MW-dev 0.240 (rr 0.307) → a second source family does NOT repair
  the cross-simulator failure, and pooling 25 MW tasks into the sources HURTS the eleven tasks.
- (e) k MW source tasks (2 subsets; without the two tasks): k=1 0.040, 2 0.037, 4 0.033, 8 0.032, 16 0.022 (rr 0.035);
  with them 0.304, 0.242, 0.273, 0.263, 0.135.
→ The within-family result replicates in a third family; transfer across families fails in every direction tested.

## A73. Crossing families (2026-12-28; dev seeds + MW-dev; scripts/gain_xfam2.py; exploratory, negative)
- Leave-one-family-out (sources = the two other families), residual reuse → base corrector: RoboMimic targets
  0.502 → 0.359 (4/4 lower), ManiSkill 0.196 → 0.377 (0/7), MW-dev 0.175 → 0.206 (4/25). Variants (family-balanced
  weights, importance weights from a domain classifier on the factual inputs, per-file context descriptors, and their
  combinations) do not repair it: best ManiSkill 0.271 (ctx+iw, 0/7), best MW-dev 0.155 (ctx+bal, 8/25).
- Pooled leave-one-task-out over all three families: eleven 0.240 (base), 0.197 (balanced), 0.206–0.211 (ctx); MW-dev
  0.089 (base), 0.093 (balanced), 0.145–0.172 (ctx). Per-family training stays best (0.173 and 0.087).
→ Scope of the method: sources must come from the target's family. Kept: corrector unchanged, trained per family.

## A71 (outcome, 2026-12-28; scripts/episode_outcome.py, scripts/gain_episode.py; negative)
- 1,500 events per unit, five choices each, episode continued with the behaviour policy. Episode success of the choice,
  mean over six ManiSkill tasks (three new tasks seeds 0–9; LiftPeg, PokeCube, PullCube seeds 5–9): keep logged 0.276,
  residual reuse 0.260, model prediction 0.260, average 0.260, trees on signed inputs 0.261, corrector 0.263, the TRUE
  one-step gain 0.262, best of the five in hindsight 0.367.
- Every estimator, including the exact one-step gain, is below keeping the logged action (significantly on PullCubeTool,
  LiftPeg, PokeCube). The one-step progress gain is not aligned with episode success, so this test cannot separate the
  estimators; corrector vs residual reuse +0.003 (significant only on PullCubeTool). Goes into the limitations.

## A74. Meta-World held-out tasks (PROTOCOL_MW.md, tag mw-protocol-1; scored once 2026-12-28; results/mw_heldout.jsonl)
- A first invocation was killed by my own 115 s timeout while loading files; it printed nothing and wrote nothing. The
  script was then run once to completion, unmodified.
- 25 held-out tasks, corrector trained on the 25 MW-dev tasks. Mean error: residual reuse 0.1155, model prediction
  0.1245, average 0.1191, trees on signed inputs 0.0887, corrector 0.0949, corrector trained on the eleven other-family
  tasks 0.1386 (lower than rr on 5/25).
- Criteria: H1 NOT met (ratio 0.82 > 0.75; lower on 13/25 < 17; Holm: significantly lower on 5, significantly HIGHER
  on 8). H2 NOT met (ratio 1.07 to the signed trees; lower on 8/25). H3 NOT met (ratios 0.76 and 0.80; lower than the
  model prediction on 14). H4 met (per-query RMSE lower on 23/25; 0.989 → 0.772). H5 NOT met (median ratio 0.91).
- By family rr → corrector: support 0.008 → 0.004, local 0.004 → 0.002, uniform 0.054 → 0.068, flip 0.395 → 0.306.
- Reading (after the fact): on most Meta-World tasks the mean of residual reuse is already almost unbiased (errors of
  0.01–0.04 with per-query RMSE ≈ 1 s), so there is little bias to remove and the corrector's own small bias shows; the
  per-query error falls by 22%. The headline claim (error of the mean halves) does NOT extend to this family's
  held-out tasks. The MW-dev leave-one-task-out result (0.175 → 0.087) was dominated by two tasks.

## A75. Redesign, stage 0 (user's design note of 2026-12-28: alpha–beta transport; existing data only)
- Form: Y^(a') = mu(z,a) + alpha r + beta c, r = surprise, c = predicted action effect, coordinates in units of the
  training-increment std. scripts/ab_dump.py (six tasks seeds 0–9, MW-dev seeds 0–1), scripts/ab_stage0.py, scripts/ab_method.py.
- Per-file optimal coefficients (pooled least squares). alpha* is clearly non-zero and the shuffled control is 0
  (|alpha_shuffled| ≤ 0.011): RoboMimic support/local/uniform/flip 0.66/0.96/0.64/0.49; ManiSkill 0.51/0.79/0.40/0.34;
  MW 0.86/0.99/0.87/0.81. beta*: RoboMimic 0.77/0.44/0.44/0.93; ManiSkill 0.91/0.79/0.87/0.91; MW 0.57/0.26/0.58/0.70.
  → beta for uniform actions is 0.44 on RoboMimic (human demos) against 0.87 on ManiSkill (noisy expert): compatible
  with the coverage hypothesis of the note.
- Counterfactual added value, R2(alpha*,beta*) − R2(0,beta0*): large for local actions (+0.47 to +0.95) and support
  (+0.06 to +0.56); small for uniform/flip on RoboMimic and ManiSkill (+0.004 to +0.07); MW uniform +0.35, flip +0.17.
  → Gate 1: the surprise carries transferable event information, concentrated in actions near the logged one. The
  counterfactual claim can be kept for those; for far actions on the two original families it is mostly beta.
- Two global constants fitted on the other tasks of the family (LOTO): gain OPE RoboMimic 0.408 → 0.313, ManiSkill
  0.198 → 0.325 (worse), MW 0.193 → 0.352 (worse); per-query RMSE/s slightly better on RoboMimic and MW. Constants are
  not enough; coefficients must depend on the query.
- Per-query alpha(x), beta(x) (boosted trees on eight dimensionless features, alternating weighted least squares; no
  batch scale s). STATE-level R2, residual reuse → alpha–beta:
    within family:        RoboMimic 0.454 → 0.620, ManiSkill 0.549 → 0.638, MW-dev 0.613 → 0.783
    leave-family-out:     RoboMimic 0.454 → 0.584, ManiSkill 0.549 → 0.615, MW-dev 0.613 → 0.661
    all other tasks:      0.613, 0.601, 0.773
  → at the state level the coefficients transfer ACROSS families in all three directions (first positive cross-family
  result). Small numbers of tasks for RoboMimic/ManiSkill here (3 each).
- GAIN level through the nonlinear cost the same predictor is worse than residual reuse (within: ManiSkill 0.199 →
  0.275; leave-family-out worse on ManiSkill and MW): a shrunk mean prediction under-states distances (Jensen term).
  As the note says, the gain needs the predictive residual variance and sampling; not yet implemented.
- Not done from stage 0: gain-level corrector without surprise inputs; replacing s (moot for alpha–beta, which has no s).

## A76. Stage 0c: coordinate-token alpha–beta with predictive variance (scripts/ab_method2.py; exploratory)
- Rows = (query, coordinate); per-token alpha, beta and a log-variance model; gain by sampling (K=16, Gaussian, independent
  per coordinate). State R2 as in A75 (within 0.616 / 0.634 / 0.799; leave-family-out 0.592 / 0.622 / 0.657; residual
  reuse 0.453 / 0.553 / 0.615) → the state-level cross-family transfer is confirmed with the token model.
- Gain OPE, residual reuse → plug-in mean → with sampling:
    within:  RoboMimic 0.417 → 0.280 → 0.498; ManiSkill 0.196 → 0.265 → 0.148; MW-dev 0.193 → 0.091 → 0.083 (18/25; RMSE/s
             0.973 → 0.763, 24/25)
    leave-family-out: RoboMimic 0.420 → 0.288 → 0.363; ManiSkill 0.199 → 0.354 → 0.167; MW-dev 0.192 → 0.379 → 0.396 (1/25)
- The variance model is badly calibrated (mean e²/v = 40, 3.5, 14 within; residuals are heavy-tailed), and Gaussian
  sampling over-states the cost on RoboMimic uniform actions (1.15 → 1.57). Sampling removes the Jensen problem on
  ManiSkill (also across families) but not in general. Gain-level use needs a better predictive distribution
  (heavy-tailed / quantile / residual resampling). State-level transfer is the robust finding so far.

## A77. Stage 1 of the redesign: a population of systems (protocol written 2026-12-28 before any stage-1 data existed)
- 240 systems on Meta-World (data/make_systems.py → data/systems_stage1.json, RandomState(20261229)); one system = one
  draw over independent axes: task (50), behaviour data (low / mixed / high noise / half uniform-random policy), hidden
  actuation disturbance (none; per-step additive noise; per-episode persistent gain + bias; strength 0.1 / 0.3 / 0.6;
  shared by the factual and twin branch, never observed), observation noise (0 or 0.3 × increment std, shared
  realisation), chunk length H (1, 4, 8), world-model quality (default / small / 25% data / 5k steps). 400 episodes of
  120 steps, 4,000 queries with exact twin outcomes per system (data/collect_sys.py; replay check stored).
- Per system: world model per spec, state-level alpha–beta quantities, and factual context (scripts/sys_ab.py):
  tail-held-out slope (model trained without the 20% most extreme logged actions, calibration slope of its predicted
  increment on them), residual persistence (correlation of consecutive cross-fitted residuals), ensemble calibration
  ratio, query-level action coverage (nearest-neighbour distance to logged actions).
- Unit of generalisation = system; splits by SERIES: leave one value of one axis out (behaviour, disturbance type,
  H, world-model quality, observation noise), and leave tasks out (5 random folds of the 50 tasks).
- Primary metric: state-level R2 against residual reuse and the model prediction; counterfactual part: R2 gain over the
  best predictor that ignores the surprise (alpha fixed to 0, trained the same way), and the shuffled-pairing control.
  Gain-level metrics (with a predictive distribution) are secondary until the variance model is fixed (A76).
- This population is DEVELOPMENT data. A sealed set of new series will be generated only after method and criteria
  are frozen (stage 3 of the note). The stop rule of the note applies: if leave-behaviour-out still fails and context
  does not help, the claim is narrowed to "within-series prior plus a few target twins".

## A78. Stage 1 results: leave-series-out on 240 Meta-World systems (scripts/sys_eval.py, results/sys_eval.jsonl; dev)
- Data: 240 systems, replay check exactly 0 on all; world models and alpha–beta dumps for all (no failure).
- State R2 per target system, sources = all systems with another value of the left-out axis (or other task fold).
  Query-level alpha(x), beta(x), ten dimensionless features; b0 = alpha fixed to 0; shuf = pairing permuted in training.
  Medians over target systems (means are dominated by a few systems whose model prediction is far off), no context:
    behaviour high / mixed / rand: rr 0.69 / 0.58 / 0.72 → ab 0.83 / 0.77 / 0.85 (ab > rr on 52/54, 52/54, 56/58)
    behaviour low: rr −0.40 → ab 0.39 (43/74); WITH context 0.59 (71/74; mean −3.79 → 0.28)
    disturbance episode / none / step: rr 0.63 / 0.60 / 0.58 → ab 0.80 / 0.77 / 0.82 (88/91, 54/55, 91/94)
    H = 1 / 4 / 8: rr 0.58 / 0.59 / 0.65 → ab 0.91 / 0.77 / 0.72 (77/77, 88/91, 57/72)
    wm default / frac25 / small / steps5k: rr 0.63 / 0.54 / 0.63 / 0.59 → ab 0.81 / 0.85 / 0.77 / 0.79 (98/99, 32/34, 50/53, 53/54)
    obs noise 0 / 0.3: rr 0.62 / 0.59 → ab 0.79 / 0.82 (143/146, 91/94); task folds: rr 0.52–0.64 → ab 0.80–0.83 (42–51 of 45–51)
- Counterfactual part: ab is above b0 on 99% of target systems in every split (b0 median 0.27–0.40), and the shuffled
  control equals b0 (0.15–0.39) → the gain comes from the event's own surprise.
- Context (nine factual system-level features): decisive when low-noise behaviour data are left out (the only series
  where the action coverage of the target lies outside the sources); neutral in the medians elsewhere, but it creates
  outliers in the means (H=1 mean −0.31, wm=steps5k −0.07, obs_noise=0 0.12, disturbance=none 0.62). Needs a robust form.
- alpha does NOT depend on the hidden-disturbance axis here: mean predicted alpha ≈ 0.85 / 0.90 / 0.80 / 0.77 (support /
  local / uniform / flip) with or without disturbance. In these systems the transferable part of the surprise is mostly
  state-dependent model error shared by both actions, not exogenous noise. To be analysed (optimal alpha* per system
  against disturbance type and strength).
- H=8 is the weakest split (57/72): longer chunks transfer less well from shorter ones.
- Optimal per-system coefficients against the axes (medians; local / uniform actions): alpha* 0.99–1.00 / 0.78–0.97 on
  every axis value, including disturbance none / step / episode (0.99 / 1.00 / 0.99 and 0.90 / 0.89 / 0.88) and strength
  0 … 0.6 → the hidden-disturbance axis does not move alpha*. beta* (uniform): behaviour low 0.12, mixed 0.42, high 0.52,
  rand 0.51; H = 1 / 4 / 8: 0.13 / 0.42 / 0.64 → beta tracks action coverage and chunk length, as the note assumed.
  Counterfactual value (R2 gain over the best surprise-free constant): local ≈ 0.96 everywhere; uniform 0.82 (H=1),
  0.45 (H=4), 0.23 (H=8).

## A79. Stage 1b: leave-one-ENGINE-out with the population (scripts/sys_ab_old.py, scripts/sys_xeng.py; dev)
- 42 systems of the other engines in the population format: ManiSkill (PhysX, Panda; 10 tasks × 3 seeds: liftpeg,
  pokecube, pullcube seeds 0–2; placesphere, pullcubetool, peginsert seeds 0–2; pickcube, pushcube, stackcube, rollball
  seeds 50–52) and RoboMimic (robosuite, human demonstrations; can, lift, square seeds 0–2, tool_hang 50–52).
  (Seeds 50–52 of the extra tasks are from the used fourth held-out set; here they are development data.)
- State R2, residual reuse → alpha–beta (alpha, beta clipped to [0, 1.5]), sources → targets:
    Meta-World (240) → ManiSkill (30):          0.544 → 0.553 (22/30 above rr; 30/30 above oi and above alpha=0)
    Meta-World + RoboMimic → ManiSkill:          0.544 → 0.560 (26/30)
    Meta-World (240) → RoboMimic (12):           0.408 → 0.462 (9/12; 12/12 above oi and alpha=0)
    Meta-World + ManiSkill → RoboMimic:          0.408 → 0.501 (10/12); Can 0.43 → 0.62, Square 0.43 → 0.51, Lift 0.48 → 0.50
  With context the numbers are within ±0.01 (0.565 / 0.563 / 0.463 / 0.470).
- Reading: across engines the coefficients do not hurt and help a little (the old gain corrector was WORSE than no
  correction across simulators), but most of the in-engine benefit (ManiSkill within-family 0.638, A75) is not reached:
  the population has only one engine and one robot. Per family the cross-engine gain is in support/uniform; flip on
  RoboMimic gets worse (0.51 → 0.46).

## A80 (2026-12-28) Context form for the population model (dev; leave-series-out, clip alpha,beta to [0,1.5])
Four variants on axes behaviour, H, wm, obs_noise (results/sys_eval.jsonl, logs/sys_eval_v0..v3.log): v0 no context, v1 all nine
context features, v2 tail + coverage, v3 coverage only (nn_logged_med, nn_logged_q90).
- behaviour=low median state R2 (rr -0.395): v0 0.406 (43/74 above rr), v1 0.582 (71/74), v2 0.559 (71/74), v3 0.576 (71/74).
- Mean outliers: v1/v2 break H=1 (mean -1.27 / -2.65; v0 0.822), steps5k (0.50 / 0.65; v0 0.755), obs_noise=0 (0.01 / -0.22; v0 0.752).
  v3 keeps these (H=1 0.798, steps5k 0.788, obs_noise=0 0.745). v3 is lower than v0 on wm=default mean (0.614 vs 0.786) and
  H=8 mean (0.641 vs 0.677); medians equal within 0.01. behaviour=low mean stays negative in every variant (v3 -0.056; rr -3.79):
  a few systems with uniform actions far outside the logged support.
- Decision: use v3 (coverage-only context) from here on. Calibration/persistence/tail features are dropped: they help
  behaviour=low no more than coverage does and cause the outliers. Clipping alone does not remove the outliers.

## A81 (2026-12-28) Gain level and action selection on the population (dev; leave-series-out; scripts/sys_gain.py)
Mean model: A80 choice. Predictive spread from cross-fitted residuals (two halves of the source systems): tree model of
log residual power + resampled normalised radius (abr); Gaussian (abg); target surprise profile per dimension (abp); ab = plug-in.
21 splits (16 axis values, n = 1200 system evaluations; 5 task folds, n = 240). results/sys_gain.jsonl.
- Per-query gain RMSE / std(g), median over systems, mean over axis splits: rr 2.06, oi 4.69, avg 3.06, ab 1.31, abr 1.36.
  abr below rr on 1002/1200; task folds 1.91 -> 1.25 (207/240). All values exceed 1: single-block gains are noisier than they vary.
- OPE error (four-family mean), median ratio to rr: ab 1.03 (582/1200 lower), abg 0.89 (672), abr 0.86 (698/1200 = 58%),
  abp 0.88; task folds abr 0.79 (155/240). Sampling removes the plug-in bias; the improvement over rr is modest and not uniform
  (H=4 1.06, H=8 1.18, disturbance=none 1.02).
- Variance calibration (residual power / predicted), median per split: 0.49-1.77 (was 3.5-40 without cross-fitting, A76).
- Action selection among the four alternatives, fraction of oracle gain (median): rr 0.240, avg 0.224, abr 0.224 (above rr on
  586/1200 = 49%), plug-in 0.167. With the option to keep the logged action: rr 0.265, avg 0.307 (905/1200), abr 0.249 (561/1200).
  NEGATIVE: better state and gain estimates do not select better actions. The surprise term is common to all alternatives of
  a query, and shrinking beta for far actions makes the choice conservative; rr takes the model's change at face value.
## A82 (2026-12-28) Value of target twins (dev; leave-series-out; scripts/sys_fewshot.py; results/sys_fewshot.jsonl)
State R2 on 2,000 other target queries, median over target systems; 16 axis splits.
- Two constants per (system, family) carry the prior: per-query alpha0(x), beta0(x) vs their system-level averages
  (priorconst) differ by <= 0.02 in every split. Oracle constants (fitted on the test queries): typically 0.79-0.82.
- Zero twins: rr 0.44-0.70, prior 0.66-0.86, oracle constants 0.69-0.94: the prior closes roughly 70-90% of the gap
  (behaviour=low: rr -0.70, prior 0.36, oracle 0.65; H=1: 0.56, 0.86, 0.94).
- Target-only constants from k twins: k=10 already matches the prior in the median (prior above target-only on 4-62% of
  systems at k=10; clearly below at k>=30). The cross-system prior is worth about ten twin queries (40 restores).
- Prior + k twins: multiplicative correction of alpha0(x), beta0(x) with K0=30 (fixed in advance) is not better than target-only
  (above it on 3-57% of systems at k=10). Empirical-Bayes constants (least squares shrunk to the prior's constants; K1 = 3, 10, 30
  compared on dev) at K1=3, k=10: above target-only on 64-78% of systems in 11 of 16 splits, 25% for H=1 and 47% for
  behaviour=low; no difference from k=100 on. rr + k twins is far below at small k (0.62-0.72 at k=10).
- Reading: the prior matters when the target has no twins at all (the deployment case); with >= 30 twins it adds nothing.

## A84 (2026-12-28) Coefficients of the population and the global-constants baseline (dev; scripts/sys_coef.py, sys_const.py)
- Best per-system constants (240 systems, per family; quantiles 10/50/90): alpha* support 0.78/0.96/1.00, local 0.98/0.99/1.00,
  uniform 0.73/0.89/0.98, flip 0.58/0.83/0.97; beta* support 0.01/0.24/0.70, local 0.01/0.09/0.44, uniform 0.06/0.33/0.77,
  flip 0.06/0.47/0.98. In this population the surprise transfers almost fully and the model's predicted effect must be shrunk;
  the gain over residual reuse comes mainly from beta, the gain over the model prediction from alpha.
- Zero-twin prediction of the constants on unseen tasks (five folds): correlation with the best constants alpha 0.67,
  beta 0.75 (local alpha 0.09: no variation to predict); median absolute error 0.10 / 0.12.
- Unseen tasks, state R2 pooled over families, median of 240: model prediction 0.046, residual reuse 0.566, two global constants
  per family (pooled least squares on the source systems) 0.614 (above rr on 155/240), prior 0.778 (above rr 222/240, above
  the global constants 171/240), best constants 0.801. Per family rr -> prior: support 0.72 -> 0.90, local 0.91 -> 0.96,
  uniform 0.44 -> 0.74, flip 0.42 -> 0.71.
- The prior closes a median 92% of the gap between residual reuse and the best constants (behaviour splits).

## A85 (2026-12-28) Coefficients chosen from the target's factual logs only (dev; scripts/sys_factual.py)
240 systems, state R2 pooled over families, median: model prediction 0.046, residual reuse 0.566; alpha = temporal persistence
of factual residuals (median 0.06), beta = 1: 0.212 (above rr on 2/240); alpha = 1, beta = factual calibration slope on
held-out logged transitions (median 0.88): 0.636 (211/240); alpha = 1, beta = slope on the held-out action tail (0.91): 0.627
(181/240); persistence + tail slope 0.261. Cross-system prior on unseen tasks: 0.778. Factual calibration finds a small part
of the shrinkage of beta (slopes ~0.9 where beta* is 0.1-0.5) and no usable alpha.

## A87 (2026-12-28) Ranking of gains and harm detection (dev; scripts/sys_gain_rank.py; results/sys_gain_rank.jsonl)
NEGATIVE. Median over target systems of the per-family Spearman correlation between estimated and true gain, and AUROC for
flagging harmful alternatives (g < -0.5 std): task folds 0-2 residual reuse 0.445/0.430/0.456 vs sampled prior 0.416/0.391/0.420
(above rr on 10/45, 11/50, 13/51 systems); AUROC 0.754/0.708/0.737 vs 0.727/0.714/0.719. Same picture for behaviour and H
splits (e.g. H=1 0.299 vs 0.239). The prior corrects the magnitude of predicted changes (RMSE, state R2), not their order:
two scalar coefficients cannot change the direction of the predicted effect, and per-query variation of beta adds rank noise.
This explains A81 (no better action selection).

## A88 (2026-12-28) Gain head on top of the transport prior (dev; leave-series-out; scripts/sys_gain3.py; results/sys_gain3.jsonl)
Second stage: XGBoost (pseudo-Huber, 400 trees) maps [rr/s, oi/s, plug-in/s, sampled/s, (sampled-rr)/s, c(y_obs)/s, 12 query
features] to g/s, s = std of the rr gain over the system's queries; source rows use stage-1 models from the other half of the
source systems. 21 splits; aggregation as A81 (median over systems, mean over splits; rr/abr numbers reproduce A81 exactly).
- 16 axis splits (n = 1200): RMSE/std(g) rr 2.06, abr 1.36, gh 1.01 (below rr on 1130/1200 = 94%); OPE ratio abr 0.86, gh 0.78
  (777/1200 = 65%); Spearman rr 0.437, gh 0.424 (above rr on 695/1200 = 58%; median not higher); harm AUROC rr 0.734, gh 0.747
  (927/1200; higher in 21/21 splits); action selection rr 0.240, avg 0.224, abr 0.224, gh 0.290 (909/1200 = 76%; above avg on
  949/1200); with the option to keep the logged action rr 0.265, avg 0.307, gh 0.310 (above rr 873/1200 = 73%, above avg 749/1200 = 62%).
- 5 task folds (n = 240): RMSE 1.91 -> 0.95 (234/240); OPE 0.65 (167/240); Spearman 0.410 -> 0.426 (160/240); AUROC 0.723 -> 0.742;
  selection 0.237 -> 0.284 (193/240 = 80%); with keep rr 0.271, avg 0.320, gh 0.301 (above rr 183/240, above avg 156/240).
- Selection higher than rr in 19/21 splits. Exceptions: H=1 (0.184 -> 0.148; 40/77 systems) and H=8 (0.399 -> 0.379; OPE ratio
  1.91, 15/72). Keep-variant: gh above avg in only 9/21 splits.
POSITIVE on development data for action selection and gain error; NOT for the order of gains; H=1 and H=8 fail. The head was
designed after A81/A87 on the same development systems, so it must be confirmed on the sealed series (frozen with the method).

## A83/A86 (2026-12-28) Second-engine population and leave-one-engine-out (dev; scripts/sys_xeng.py, sys_gain3_xeng.py)
A83: 63 ManiSkill systems (data/make_systems_ms.py; 7 tasks x 9; axes as stage 1, wm default/small), collected with
data/collect_sysms.py (240 episodes x 60 steps, 2000 events, canonical restore); replay max diff 0.0 on all 63
(results/sysms_collect.jsonl). Median best constants per system (mean over families): alpha* 0.66, beta* 0.71
(Meta-World: 0.91, 0.29); model prediction R2 0.376.
A86, pooled state R2, medians (results/sys_xeng.jsonl, lines with "setting"; logs/sys_xeng_full.log):
- Meta-World (240) -> ManiSkill (63): rr 0.493, Meta-World global constants 0.315, prior 0.550 (above rr 48/63, above the
  constants 61/63), best constants 0.639; median share of the rr-to-best gap closed per system 0.63, of the median gap 0.39.
  Per task prior above rr on 5-9 of 9 systems (liftpeg 5, pickcube 8, pokecube 9, pullcube 7, pushcube 6, rollball 7, stackcube 6).
- Other ManiSkill tasks -> ManiSkill task: constants 0.590, prior 0.632 (63/63).
- Meta-World + other ManiSkill tasks -> ManiSkill task: prior 0.613 (58/63); pooling with the large population is slightly
  worse than ManiSkill sources alone (0.632).
- ManiSkill (63) -> Meta-World (240): rr 0.566, prior 0.638 (183/240), but two ManiSkill constants 0.680 (prior above them on
  68/240 only), best 0.801. NEGATIVE for the per-query model with a small source population.
Gain level, Meta-World -> ManiSkill (results/sys_gain3_xeng.jsonl): gain head OPE ratio 1.35 (better on 15/63: WORSE),
RMSE 0.847 -> 0.875 (26/63: no gain), Spearman 0.652 -> 0.660 (43/63), harm AUROC 0.828 -> 0.848 (55/63), selection
0.214 -> 0.305 (48/63); with the option to keep the action rr 0.360, average of the two 0.516 (62/63), gh 0.431 (48/63).
An early run on the first 29 systems (results/sys_xeng_early28.jsonl, sys_gain3_xeng_early.jsonl) was a rehearsal of the scripts.

## A90 (2026-12-28) Review W1: is learning alpha necessary? (dev; scripts/sys_w1.py, sys_w1_ms.py; results/sys_w1*.jsonl)
Pooled state R2 per target system, medians. Variants: (alpha, beta) fixed, learned on the sources, or oracle per family.
Meta-World, five task folds, n = 240 (difference to the full model with a 95% bootstrap interval over tasks):
  (0,1) 0.046; (1,1) 0.566; (1,0) 0.543; (1,0.25) 0.644; (1,0.5) 0.689; (1, one source beta) 0.605; two source constants 0.610;
  (alpha(x), 1) 0.644 [full better by +0.125, CI +0.090..+0.175]; (1, beta(x)) 0.774 [full - this = -0.002, CI -0.005..-0.001;
  full better on 96/240]; full 0.772; (1, oracle beta) 0.791; oracle pair 0.801.
  -> On Meta-World learning alpha is NOT needed: alpha = 1 with a learned beta is as good as the full model (the reviewer is right).
     Fixed shrinkage (1, 0.5) already gives 0.689; the learned beta adds +0.08 over it (full better on 213/240, CI +0.033..+0.055).
ManiSkill, n = 63 (alpha* median 0.66):
  Meta-World sources: (1,1) 0.493; (1,0.5) 0.489; (1, beta(x)) 0.512; (alpha(x), 1) 0.569; full 0.550 (above (1, beta(x)) on 60/63,
  level with (alpha(x),1): 31/63); (1, oracle beta) 0.549; oracle pair 0.639.
  Other ManiSkill tasks as sources: (1, beta(x)) 0.560; (alpha(x), 1) 0.607; full 0.628 (above them on 61/63 and 54/63);
  (1, oracle beta) 0.549; oracle pair 0.639. Both populations as sources: 0.530, 0.593, full 0.616 (61/63, 43/63).
  -> On ManiSkill the surprise coefficient carries the improvement: with alpha = 1 even the oracle beta stops at 0.549.
Conclusion: which coefficient matters differs between the two populations (beta in Meta-World, alpha in ManiSkill). A
one-coefficient method that is right for one population loses 0.07-0.13 on the other; the two-coefficient model is at or within
0.002 of the best one-coefficient variant in every setting except Meta-World -> ManiSkill, where it is level with (alpha(x), 1).
The paper must (i) report these rows, (ii) stop implying that alpha is learned usefully on Meta-World, (iii) state the claim
as "which of the two coefficients matters is system-dependent and not visible in the logs".

## A91 (2026-12-28, rn05) Review W3: Adaptive Residual Transport (ART, arXiv 2612.09871) as a factual-only baseline (dev; scripts/sys_art.py, sys_art_report.py; results/sys_art.jsonl, sys_art_k512.jsonl; reports/sys_art_summary.txt; check tests/test_sys_art.py)
ART: Y(b) = mu(b) + K r_a, K = (B + A_ba D_a)(B + D_a + N)^-1, fitted on the target's factual residuals only (beta fixed at 1, alpha a
matrix). Adaptation (all listed in the script docstring): N = 0 (no readout); B0 = diagonal ensemble variance, ART's gamma rule;
per-action covariances from the 128 nearest logged actions of held-out factual residuals (ART: 128 per grid action); candidates
A = I / gain sqrt(tau_b/tau_a) / Gaussian transport map D_a -> D_b (multi-dimensional gain x rotation); ART's NLL + one-SE selection
on disjoint factual validation; two-fold cross-fitting; no frame guard (2-D only). Check: b = a gives K = I exactly; on data from
ART's own model (shared error + action-dependent gain and direction) ART lifts R2 0.42 -> 0.68 and selects the full map.
Median state R2 (same per-system scores as A90):
  Meta-World (240): rr 0.566; ART 0.521 (above rr on 5/240; selected const 253, gain 57, full 170 of 480 folds); per-system best of
    the three ART candidates 0.569; k = 512: 0.523 (24/240). TwinPrior 0.772, better than ART on 220/240, median diff +0.237,
    task-clustered 95% CI [+0.174, +0.296].
  ManiSkill (63): rr 0.493; ART 0.503 (13/63), best of three 0.515; k = 512: 0.497. TwinPrior (Meta-World sources) 0.550, better on
    48/63, +0.062 [+0.042, +0.092]; (other ManiSkill tasks) 0.628, better on 63/63, +0.116 [+0.100, +0.160].
-> ART is at most level with residual reuse here. Reason: its correction reshapes how the residual is carried across actions
   but keeps the model's predicted effect at full weight; in Meta-World the dominant error is the overstated effect (beta* 0.1-0.5),
   which no factual covariance reveals (Proposition 1). Where the disturbance follows ART's model it works (synthetic check).

## A89 (2026-12-28; recorded here 2026-12-28 evening by the rn05 session) CWM alignment and 48 image systems (dev; run by the session "MetaCFR-S 项目交接"; report reports/cwm_alignment.md, tables reports/cwm_alignment_tables.md, reports/sysimg_tables.md; results/cwm_*.jsonl, results/sysimg_*.jsonl)
Not rerun by the rn05 session; numbers below are copied from the report.
CWM official benchmarks (HandReach, FetchReach, Ball-in-Cup + 8 variants; frozen DINOv2-S, one-frame history, 3 seeds), physical
coordinates through the readout: official numbers reproduced (reuse 0.86/0.96/0.92 vs predictor 0.40/0.46/0.42 in their scoring);
alpha* 0.93/0.99/0.97, beta* 1.26/1.16/1.26 (> 1); two constants (cv) 0.927/0.976/0.963 vs reuse 0.886/0.966/0.925; constants from
the other simulators 0.924/0.972/0.962; tree prior from the other simulators 0.868/0.954/0.937 (<= reuse); state-population
TwinPrior zero-shot 0.668/0.700/0.338 (FAILS); gain-fault variants (hand_affine50/100: a share lambda of the actuator bias scales
with the command) alpha* 0.71 / -0.01, reuse 0.670 / -0.115. In DINOv2 feature space reuse is below the model alone.
48 image systems (median R2; TwinPrior vs constants fitted on the same training systems): features, leave tasks out 0.409 vs 0.388
(+0.031 [+0.024,+0.036], 48/48), reuse 0.190; features, transfer from state systems 0.295 vs 0.251; readout (twin-frame target)
0.585 vs 0.548 (+0.011), reuse 0.509; readout with simulator-state target 0.120 vs 0.122 (no advantage); state world model on the
same data 0.743 vs 0.551 (+0.127). TwinPrior above reuse on 43-48 of 48 in every version.
-> In the paper since this commit: paragraph "Image world models" (Section 5.5), Appendix C with Tables tab:cwm and tab:img,
   limitations, abstract and conclusion. Not done: PassWater (fourth simulator, env not approved), other encoders, history > 1.

## A92 Sealed series of the population results (PROTOCOL_POP.md, tags pop-protocol-1/-1a/-1b; scored ONCE 2026-12-28)
Thresholds adopted by the user as drafted. Sources: 240 Meta-World development systems. S1 = 120 new Meta-World systems
(60 same values, 60 new values), S2 = 28 new ManiSkill systems (same seven tasks, new seeds). Replay exact on all 148.
results/pop_score.jsonl (git da23fc7, clean tree), reports/pop_sealed_score.txt.
P1 PASS +0.179 (0.771 vs 0.592), 114/120 above rr. P2 PASS gap closed 90%. P3 PASS above two source constants 70% (84/120;
threshold 60%), above calibration slope 91%. P4 PASS above both controls 93%. P5 PASS gain head RMSE below rr 96%, mean-gain
error ratio 0.60, selection above rr 83%. P6 PASS (new values) +0.289 (0.775 vs 0.486), 57/60. P7 PASS (S2) 25/28 (0.555 vs 0.463).
Without thresholds: S1 best constants 0.790, two source constants 0.571, slope 0.640, controls 0.318/0.350. S2 best 0.620,
source constants 0.244; M+S sources: S1 0.746 (112/120), S2 0.609 (28/28). Target twins S1: k0 0.769, twins alone 0.776/0.785/0.788,
prior+twins 0.783/0.787/0.788 at 10/30/100; S2: k0 0.548, twins 0.606/0.613/0.614, prior+twins 0.604/0.613/0.615.
Gains S1: RMSE 0.93 vs 1.84, AUROC 0.757 vs 0.743, Spearman 0.445 vs 0.432, captured gain 0.305 vs 0.303 (medians; new-value
systems 0.266 vs 0.273; H=4 0.292 vs 0.386). S2: selection 0.294 vs 0.111, but mean-gain error ratio 1.38 (NEGATIVE, as in dev).
Added after the tag, before scoring, at the user's request (amendment 2, no thresholds):
- beta only (alpha = 1): S1 0.772 vs TwinPrior 0.771, TwinPrior above on only 53/120 (new values 0.778 vs 0.775, 25/60) ->
  NEGATIVE for "alpha must be learned" in Meta-World, same as A90. S2: 0.503 vs 0.555, TwinPrior above on 25/28.
- ART: S1 0.526 (above rr on 11/120; TwinPrior above ART 115/120; best of its 3 candidates 0.595); S2 0.463 (TwinPrior above 25/28).
Deviations: amendment 1 (S2 seeds 5200+i overflow the collector; changed to 4200+i before any S2 data existed), amendment 2.
Caveats written in the paper: no new tasks in S1 (all 50 in development); S2 keeps the seven development tasks.
-> Paper: abstract, contributions, paragraph "Sealed test" (Section 5.5), limitations, Appendix C (Table tab:sealed). Main text 9 pages.

## A93 Image population with CWM predictors, all 240 systems (user 2026-12-29: "the current model is too toy; switch to CWM-type models and rerun")
Image versions of all 240 specs (data/systems_img.json: the 48 of A89 + 192 new; obs-noise axis dropped (pixels), no world-model
axis: every system uses the official CWM recipe, three seeds, DINOv2-S CLS features, one-frame history). New realisations of
the episodes; twins exact. Pipeline scripts/aux/sysimg240_node.sh (rn04), dumps /var/tmp/cfrisk/sysimg (rn04) and
/var/tmp/cfrisk/sysimg240 (rn05 copy, 41 GB, gone Jan 3); ab_physd/ab_phys in ~/cfrisk_data/cwm/sysimg240.
Predictor: counterfactual-increment R2 of the model alone about 0 (median -0.001 physd), selected step median 800 of 20,000,
best beta about 0.45; readout R2 median 0.978 (10th percentile 0.862). Median best constants physd: alpha 0.85/0.92/0.76/0.63,
beta 0.50/0.45/0.43/0.48 (support/local/uniform/flip).
Unseen tasks, five folds, median R2 (scripts/sysimg_main.py, results/sysimg_main.jsonl, reports/sysimg_main_tables.md):
 physd: reuse 0.505, ART 0.464, beta-only 0.561, alpha-only 0.568, two source constants 0.556, TwinPrior 0.602, best constants 0.609.
   TwinPrior above reuse 240/240 (+0.089 [+0.074,+0.099]), above constants 214 (+0.018 [+0.013,+0.022]), above beta-only 207
   (+0.027), above alpha-only 181 (+0.008). Control alpha=0: 0.112. Twins: prior alone 0.599; 10/30/100 twins 0.563/0.592/0.604.
 feat: reuse 0.206, beta-only 0.245, alpha-only 0.396, constants 0.361, TwinPrior 0.413 (240/240 above reuse, constants, beta-only), best 0.408.
 phys (simulator-state target): reuse 0.056, constants 0.142, TwinPrior 0.143 (above constants 143/240: NO advantage), best 0.160.
 state (MLP ensemble, same data): reuse 0.586, constants 0.532, beta-only 0.779, TwinPrior 0.779 (225 above reuse, 188 above
   constants, 108 above beta-only), best 0.801, ART 0.526.
Leave one value out (physd): TwinPrior above reuse for every value, CI excludes zero; smallest H=1 (+0.025), above constants only 38/77 at H=1.
Transfer from the 240 MLP state systems (no image system in training): physd 0.580 (230/240 above reuse; constants 0.479), feat 0.304 (239/240).
Gain level (scripts/sysimg_gain.py, results/sysimg_gain.jsonl; five task folds, medians): physd gain head RMSE/s 0.934 vs 1.006
 (234/240), mean-gain error ratio 0.72 (162/240), Spearman 0.356 vs 0.243 (235), harm AUROC 0.682 vs 0.628 (236), selection
 0.188 vs 0.083 of the oracle's gain (227/240); sampled transport alone 0.138 (181/240). Exceptions: mean-gain ratio 1.63 at H=1
 and 2.44 at H=8; selection at H=8 0.327 vs 0.308 (44/72). state (MLP, same data): selection 0.361 vs 0.312 (187/240), ratio 0.57.
Reading: on CWM-type models the prior still beats residual reuse on every system and both coefficients are needed (unlike MLP,
where beta-only ties), but most of the gain is reached by two population constants (+0.018 over them in physd, +0.055 in feat),
and decisions improve more than on MLP in relative terms (from a low base). NOT in the paper yet: waiting for the user's choice
(CWM as main experiment, or side by side with MLP).

Addendum to A93 (2026-12-29, user: "cwm为主吧"): the image population is the main experiment of the paper; state/MLP results are
secondary (Appendix B, Sec. 5.5). No new experiments were run for this; all numbers in the main text come from
results/sysimg_main.jsonl, sysimg_gain.jsonl, sysimg_coef_*.json. The image results remain development results (nothing sealed).

## A94 Why the image predictors are weak (2026-12-29/30; user: "is the paper at 5? if not, keep iterating"; all 12 GPUs released)
Diagnosis on the 240 image systems (scripts/sysimg_diag_effect.py -> results/sysimg_diag_effect.json): the predicted action effect
correlates with the true effect (twin minus logged outcome) at 0.07-0.40 for the image predictors and 0.26-0.60 for the state MLPs
on the same data; even on hand position the image residual is about 0.8 sd of the logged increment. Two candidate fixes were
tested on 24 systems (every tenth), official recipe otherwise, paired with the A93 fits (scripts/sysimg_hist_cmp.py):
- longer predictor history (2, 4, 8 consecutive frame/action tokens; sysimg_ab.py HIST): held-out error ratio 0.99 (h2), 0.97 (h4)
  and 0.96 (h8), n=24 each; model-alone R2 and best constants unchanged. NEGATIVE.
- narrower predictor (width 256 instead of 1024; HID): ratio 1.01, later checkpoint (1800 vs 550), nothing else changes. NEGATIVE.
  (width 64 was started and stopped by me after one system; h8 results are in results/sysimg_ab_h8.jsonl.)
So the weakness is not history or capacity. It follows block length: model-alone R2 (uniform + sign flip) is -0.02 at H=1 and 4 and
0.26 at H=8; beta* 0.23 / 0.47 / 0.72. Decision (mine): extend the population along block length (A95) instead of changing the recipe.
sysimg_ab.py got env options HIST, HID, WD, TAG, SYSIMG_IN/OUT, SAVEFIT; defaults reproduce A93 (predict_h equals the official
predict within float16 rounding at history 1).

## A95 Image population extended to H = 16 and 32 (100 new systems img0240-img0339)
data/make_systems_img_h.py: every task once with H=16 and once with H=32, other axes drawn as before, simulator seeds 6000+i,
appended to data/systems_img.json (first 240 entries unchanged). Collection, encoding, state models on rn04 (sysimg240_node.sh);
CWM fits shared between rn04, rn05 and rn03 (scripts/aux/sysimg_fit_extra.sh, shared claims). These are development systems.

Result of A95 (340 systems, readout coordinates, unseen tasks; results/sysimg_main340.jsonl, reports/sysimg_main340_tables.md):
model alone 0.044, reuse 0.507, constants 0.553, beta-only 0.551, alpha-only 0.571, TwinPrior 0.594, best 0.607; above reuse 325/340,
above constants 302. Model-alone R2 by block length (family mean, median over systems): -0.01, -0.01, 0.14, 0.26, 0.36 for H = 1, 4, 8,
16, 32; beta* 0.20, 0.47, 0.69, 0.92, 0.95; alpha* 0.86, 0.76, 0.68, 0.61, 0.54. The claim "above residual reuse on every system"
of A93 does not survive the extension; the exceptions are long-block systems, mostly expert data.

## A96 System-level context inputs for the image population (2026-12-30, my decision, development data)
scripts/sysimg_main.py SYSCTX=1 appends, per system and family, the medians over the system's queries of the six scale inputs
(log n_c, log n_r, log e_c, log e_a, log e_c/n_c, log n_r/n_c); SYSCTX=2 also log2 H. Test on 340 systems (scripts/sysimg_ctx.py,
results/sysimg_ctx.jsonl): unseen tasks above reuse 325 -> 330 (ctx1) / 331 (ctx2); leave-one-H-out above reuse 288 -> 321 / 317,
above constants 237 -> 295 / 285, median 0.575 -> 0.594 / 0.591. Adopted SYSCTX=1 (H itself adds nothing) for the image experiments.
This is a change of the inputs relative to the method frozen for the state-model sealed series; that series is not affected and not
rerun. Full analysis with SYSCTX=1: results/sysimg_main340c.jsonl, reports/sysimg_main340c_tables.md (reuse 0.507, constants 0.553,
alpha-only 0.570, TwinPrior 0.596, best 0.607; above reuse 330/340 (+0.081 [0.065, 0.097]), above constants 307 (+0.031 [0.025,
0.037]), above alpha-only 241 (+0.005); leave-one-value-out above reuse on 1294/1360; ART 0.475; feature space 340/340 and 339/340;
state MLPs on the same data: reuse 0.566, constants 0.311, beta-only 0.706, TwinPrior 0.714). Gains (results/sysimg_gain.jsonl,
n_sys 340, sysctx true): gain head best on every measure; selection 0.201 vs 0.102 on unseen tasks (92 %), mean-gain ratio 0.67;
exception one-step blocks (ratio 1.52). Benchmarks (scripts/cwm_prior_img.py, results/cwm_prior_img.jsonl): image-trained prior
0.89 / 0.78 / 0.58 in readout coordinates against residual reuse 0.91 / 0.97 / 0.94: still below. Paper rewritten for the 340
systems (main text 9 pages). PROTOCOL_IMG_DRAFT.md proposes a sealed image series; thresholds await the user.

## A97 (2026-12-30) Benchmarks: sources from other benchmark environments, and target twins (post hoc, exploratory)
Why the image-trained prior stays below residual reuse on the clean CWM benchmarks: there alpha* is 0.93–0.99 and beta* 1.16–1.26
with residual reuse at 0.91–0.97, while no system of the 340 has residual reuse above 0.9 (4 above 0.8) and the population's
best constants reach 0.55–0.76. Two checks, both after the benchmark numbers were known:
(1) scripts/cwm_prior_mix.py (results/cwm_prior_mix.jsonl): sources = 340 image systems + the benchmark dumps of the OTHER
environments (each added REP times). REP=20: hand 0.887, fetch 0.954, cup 0.904 (reuse 0.906 / 0.966 / 0.940); gain-fault variants
0.756 and 0.314 (reuse 0.728, 0.151). REP=100: 0.895 / 0.955 / 0.839. Benchmark sources only (ONLYBM=1): 0.881 / 0.956 / 0.948,
gain-fault 0.714 / 0.120. Zero-shot therefore stays at or just below residual reuse on the clean benchmarks (one exception, cup
with benchmark-only sources); a larger benchmark-like population is not expected to change this and is not built.
(2) scripts/cwm_fewshot.py (results/cwm_fewshot.jsonl): half of the queries test, k query events of the other half as twins,
20 draws. Two constants from twins alone: k=10 0.931 / 0.971 / 0.965, k=30 0.936 / 0.975 / 0.968, above reuse in all draws at
k=30. Shrinking toward the image prior hurts at k<=10 on the clean benchmarks (k=3: 0.904 / 0.919 / 0.821) and helps on the
gain-fault variants (k=3: 0.468 / 0.763 against twins 0.266 / 0.726, reuse 0.140 / 0.734); shrinking toward (1,1) is the better
default on the clean ones (k=3: 0.925 / 0.973 / 0.956). Paper: one sentence in "Published benchmarks", details in Appendix E.

## A98 (2026-12-30) Sealed image series: criteria adopted, protocol tagged
The user adopted criteria I1-I6 of the draft as proposed ("采用"). PROTOCOL_IMG.md (was PROTOCOL_IMG_DRAFT.md) is binding from tag
img-protocol-1, which also fixes data/make_systems_img_s3.py, scripts/img_score.py and scripts/aux/sysimg_spec_node.sh (tested
end to end on two development systems, outputs deleted). No sealed specification or data existed at the tag.

## A99 (2026-12-30) Sealed image series scored once: I1-I6 all pass
See PROTOCOL_IMG.md "Outcome". 120 systems (s3i0000-0119), 0 failures, replay exact. TwinPrior 0.584 vs residual reuse 0.519
(113/120; +0.066 [+0.052, +0.076]), constants 0.526 (105/120), best 0.604; new values 55/60; feature space 120/120 twice; gap
closed 88 %; gain-head selection 117/120. Honest notes: alpha-only 0.576 is within 0.004 of the full prior (prior above on 76);
ART 0.502 below residual reuse; sealed tasks are the development tasks. Paper: abstract, contributions, Section 5.5 (new
paragraph "Sealed test"), limitations, conclusion, new Appendix "Sealed image series" (Table tab:sealedimg); main text 9 pages.
Sealed dumps: rn03 /scratch/hmn2q_cfrisk/s3 (8.9 GB, no fits); rn05 and rn04 /var/tmp/cfrisk/s3 (with fits; node-local).

## A100 (2026-12-30) Is there headroom above two scalar coefficients? (diagnostic, development systems)
scripts/sysimg_headroom.py, scripts/sysimg_headroom_nl.py (results/sysimg_headroom_*.json). Per system and family, richer maps
from (r, c) to the twin increment fitted on half of the target's twins (~1,000) and scored on the other half. Readout: scalar
pair 0.611, per-coordinate pairs 0.629 (median gain 0.008; 279/340), full linear map 0.663 (+0.019; 250/340); boosted trees on
the remainder of the scalar fit (85 systems): +0.010 median, 46/85 higher, 10th-90th percentile -0.035 to +0.196. Feature space:
per-coordinate +0.001, full map overfits. State models: +0.020 and +0.043. Conclusion: for the median system the two scalars are
close to the ceiling of what r and c carry even with 1,000 target twins; a richer transport is not pursued. Paper: Appendix F
paragraph "Is there more than two numbers?".

## A101 (2026-12-30) Image systems in a second engine (ManiSkill) and cross-engine transfer of the image-trained prior
data/make_systems_msimg.py (84 systems msi000-083: 7 tasks x 12, H in {1,4,8,16}, seeds 3000+i), data/collect_sysmsimg.py
(collect_sysms.py + frames; factual start/outcome of each query rendered through the same restore as the twins, because PhysX
restores differ from continued stepping; replay exact on 84/84; stepped-vs-restored median 1e-4 sd, q90 over systems 0.045),
driver scripts/aux/sysimg_spec_node.sh with COLPY/COLSCRIPT/NOSTATE (no state models), fits by scripts/sysimg_ab.py (two
default-preserving changes: state dimension from the data; factual features from cf_fact0/1 when present).
Evaluation scripts/msimg_eval.py, run once (results/msimg_eval.jsonl); no criteria fixed in advance, so not a sealed test.
Readout, prior trained on 340 Meta-World image systems: model 0.282, reuse 0.213, MW constants 0.304, beta-only 0.216, alpha-only
0.396, TwinPrior 0.390, best 0.430; above reuse 84/84 (+0.174 [+0.162, +0.197]), above model 81, above constants 78 (+0.088),
above alpha-only 28 (so the effect coefficient adds nothing there); gap closed 81 %. Feature space: reuse -0.06, constants 0.17,
prior 0.27 (84/84 twice). Within ManiSkill (leave one task out) 0.428 (constants 0.399); both populations 0.414.
Data: rn05 /var/tmp/cfrisk/msimg (all dumps; feats of 42), rn04 the other feats (gone Jan 1), rn03 /scratch/hmn2q_cfrisk/msimg
(dumps + meta). Paper: abstract, contributions, Section 5.5 "Another engine", Appendix F paragraph; main text 9 pages.
A101 addendum: gain level on ManiSkill with everything trained on Meta-World (scripts/msimg_gain.py, results/msimg_gain.json):
selection share 0.102 (reuse) / 0.114 (model) / 0.131 (sampled transport) / 0.232 (gain head; above reuse on 84/84); RMSE 0.84
vs 0.93 (96 %); rank correlation 0.59 vs 0.40; mean-gain error ratio 1.00 (51 %): not improved.

## A102 (2026-12-31) A second encoder (DINOv2-B) on new systems; paired with DINOv2-S on the same episodes
data/make_systems_img_enc.py (60 systems enc0000-0059, seeds 8000+i, axes as development with H in {1,4,8,16,32});
scripts/sysimg_encode.py with ENC (primary encoder) and ENC2 (further encoders of the same frames into <base>_<encoder>);
bases rn05 /var/tmp/cfrisk/encb (DINOv2-B) and /var/tmp/cfrisk/encb_dinov2s_cls (DINOv2-S), dumps also on rn03
/scratch/hmn2q_cfrisk/{encb,encb_dinov2s_cls}; 0 failures. Evaluation scripts/pop_transfer_eval.py (prior of the 340 DINOv2-S
development systems, task folds without the target's task; run once per version; no criteria fixed in advance).
DINOv2-B readout: model 0.205, reuse 0.583, constants 0.572, beta-only 0.605, alpha-only 0.635, prior 0.638, best 0.643; above
reuse 56/60 (+0.053 [+0.040, +0.077]), above constants 55 (+0.052 [+0.023, +0.072]); feature space 0.381 vs 0.151 / 0.310 (60, 59).
DINOv2-S same episodes: 0.167 / 0.580 / 0.581 / 0.604 / 0.626 / 0.624 / 0.639; above reuse 57, constants 53; feature 0.387 vs
0.142 / 0.306. Other encoder families (MAE, SigLIP, CLIP...) need a download of weights and were not tested.
Paper: Section 5.5 "Another encoder, another engine", Appendix F "A second encoder"; contributions and "One coefficient or two"
now state that which coefficient matters depends on the world model and the prior over both matches the better one
(sealed: images 0.576 / 0.553 / 0.584; state models on the same episodes 0.599 / 0.654 / 0.676). Conclusion folded into the
last section. Main text 9 pages.

## A103 (2026-12-31) Transfer to other predictor recipes (existing dumps of A94)
scripts/pop_transfer_eval.py on the A94 variants (24 development systems each; history 2 / 4 / 8, width 256; same episodes as the
default-recipe systems, which are excluded as sources through the task folds): readout prior 0.548 / 0.527 / 0.509 / 0.548,
reuse 0.470 / 0.445 / 0.418 / 0.453, constants 0.481 / 0.459 / 0.464 / 0.491; above reuse 24/24 for all four; above constants
24 / 24 / 22 / 22; gap closed 0.94 / 0.92 / 0.89 / 0.95; feature space above both on 24/24 each. results/pop_transfer.jsonl
(names recipe_h2, recipe_h4, recipe_h8, recipe_w256). Paper: Appendix F "Other predictor recipes", one clause in Section 5.5.

## A104 (2026-12-31) Encoders of other families: MAE and SigLIP 2 (user approved the weight download)
Weights timm/vit_base_patch16_224.mae and timm/vit_base_patch16_siglip_224.v2_webli (specs mae_cls, siglipb_global, 768-d) in
the HF cache of rn05, copied to rn04 and rn03. data/make_systems_img_enc2.py: 60 new Meta-World image systems enc1000-1059
(seeds 8100+i, random seed 20270108, axes as A102). scripts/aux/enc2_node.sh on rn05 and rn04 (30 systems each): frames encoded
with MAE (base encmae), SigLIP 2 (encmae_siglipb_global) and DINOv2-S (encmae_dinov2s_cls); own predictor and readout per
version (median held-out readout R2 0.987 MAE, 0.981 SigLIP 2); 180 fits, 0 failures, replay exact. Evaluation
scripts/pop_transfer_eval.py (prior of the 340 DINOv2-S development systems, folds without the target's task), run once per
version, no criteria fixed in advance (names enc_mae, enc_siglip2, enc2_dinov2s in results/pop_transfer.jsonl).
Readout (model / reuse / constants / beta-only / alpha-only / prior / best):
MAE 0.144 / 0.622 / 0.624 / 0.659 / 0.670 / 0.674 / 0.695; above reuse 55/60 (+0.052 [+0.039,+0.074]), constants 54
(+0.024 [+0.018,+0.044]), alpha-only 40; gap 88%.
SigLIP 2 0.069 / 0.556 / 0.568 / 0.593 / 0.613 / 0.623 / 0.632; above reuse 58 (+0.064 [+0.046,+0.094]), constants 53
(+0.023 [+0.017,+0.050]), alpha-only 44; gap 92%.
DINOv2-S same episodes 0.053 / 0.578 / 0.598 / 0.622 / 0.634 / 0.649 / 0.658; above reuse 57 (+0.060 [+0.049,+0.103]),
constants 53, alpha-only 47.
Feature space (reuse / constants / prior): MAE 0.294 / 0.393 / 0.475 (above 58, 57); SigLIP 2 0.088 / 0.279 / 0.359 (60, 60);
DINOv2-S 0.165 / 0.329 / 0.413 (60, 60).
Figure 3 row "Other encoders" now pools DINOv2-B, MAE and SigLIP 2: 169/180 above reuse, +0.058 [+0.043,+0.077].
Paper: Section 5.5, Appendix F "Encoders of other families", limitation "one encoder family" removed, refs he2022masked,
tschannen2025siglip. Dumps: rn05 /var/tmp/cfrisk/encmae* (until Jan 3), ab_phys and ab_physd also rn03 /scratch/hmn2q_cfrisk/encmae*.

## A105 (2026-12-31) Outside reading of the draft; gain head without transport (NEGATIVE for the coefficients); model strength
A fresh reviewer agent read paper/main.tex only and rated the draft 3/6 (borderline reject). Main points: the prior wins where
models are weak; on images alpha alone does the work; the decision-level result is not attributable to the coefficients;
number inconsistencies between text and appendices; pasted earlier drafts in Appendices B and G.
(1) Gain head ablation, scripts/sysimg_gain.py with GHABL=1 (inputs: reuse gain, model gain, logged cost, query inputs; plug-in
and sampled transport gains removed), 340 development systems, SYSCTX=1, same splits, run once (results/sysimg_gain.jsonl,
ablation="notransport"). Leave-one-value-out (1,020, weighted as Table 3): RMSE 0.90 (full 0.89), mean-gain ratio 0.81 (0.80),
rank corr. 0.421 (0.424), selection 0.234 (0.236), selection or keep 0.288 (0.285). Unseen tasks: 0.90 (0.90), 0.70 (0.67),
0.421 (0.423), 0.208 (0.201), 0.258 (0.251). -> The gain head does NOT need the transported predictions; the decision-level
improvement comes from gain-level supervision by source twins. Written as such in abstract, contributions, Section 5.4, Table 3.
(2) By model strength (results/sysimg_coef_physd340c.json, unseen tasks): model R2 < 0 (131): reuse 0.495, alpha-only 0.561,
prior 0.648, above reuse 131, above alpha-only 119 (+0.049); 0-0.1 (66): 0.464/0.552/0.564, 66, 48; 0.1-0.3 (50):
0.438/0.518/0.534, 50, 28; 0.3-0.5 (43): 0.500/0.570/0.577, 38, 22; > 0.5 (50): 0.650/0.704/0.706, 45, 24. Improvement over reuse
+0.116 -> +0.039, positive in every group; beta adds only in the weakest group. Paper: "One coefficient or two", Appendix F.
(3) Text: abstract shortened and restated; Proposition 2 remark (sampling removes the bias only if the law is right);
"our earlier work" removed (anonymity). Still open from the reading: Appendices B and G are in the notation of earlier versions;
state-model numbers (0.71 / 0.78 / 0.772 / 0.779) come from different populations and are not disentangled in one place;
benchmark residual-reuse numbers differ between Table 5 and Appendix F text; simulator-state target only in the appendix.

## A106 (2026-12-31) Four times the logged data (development; asked by the outside reading: "under-trained models")
data/make_systems_img_big.py: 40 new specifications (seeds 8200+i, random seed 20270109), each realised with 400 (sml) and
1,600 (big) logged episodes via the optional spec field "episodes" (data/collect_sysimg.py); rn05 + rn04, 80 fits, 0 failures;
prior of the 340 development systems unchanged (scripts/pop_transfer_eval.py, name bigdata, one evaluation, no criteria).
Fit rows 32.5k -> 130k; selected step median 800 -> 3,750; held-out factual MSE 0.055 -> 0.045; readout R2 0.969 -> 0.987.
Readout (model / reuse / constants / beta-only / alpha-only / prior / best): 400 episodes 0.065 / 0.549 / 0.559 / 0.570 / 0.592 /
0.593 / 0.611, above reuse 39/40 (+0.050), constants 36, alpha-only 25; 1,600 episodes 0.056 / 0.505 / 0.552 / 0.552 / 0.559 /
0.573 / 0.612, above reuse 38/40 (+0.050), constants 37, alpha-only 28. Paired (big - sml): model -0.002 (19/40), reuse -0.021
(17/40), prior -0.009 (18/40). Feature space: model 0.053 -> 0.090 (32/40 higher), prior 0.402 / 0.398, above reuse 40/40 both.
-> More data improves the factual fit but NOT the model prediction on twin queries; the population's weak model predictions are
not an artefact of short training. It does not produce a strong-model regime either; for that see the grouping of A105 (2).
Dumps: rn05 /var/tmp/cfrisk/imgbig (until Jan 3), ab_phys and ab_physd also rn03 /scratch/hmn2q_cfrisk/imgbig.

## A107 (2027-01-01) Text: benchmark normalisation, Appendices B and G (no new results)
Table 5 (benchmarks) was in the benchmark paper's normalisation (1 - SSE / Var(y_cf), "R2_cf" in results/cwm_*.jsonl) while the
text of Appendix F and Section 5.5 used ours (1 - SSE / sum t^2, "R2_t"); hence residual reuse 0.886 / 0.966 / 0.925 in the table
against 0.906 / 0.966 / 0.940 in the text. Table 5 and its paragraph are now in our normalisation throughout (model 0.537 / 0.468 /
0.564; reuse 0.906 / 0.966 / 0.940; constants own twins 0.940 / 0.976 / 0.970; other simulators 0.937 / 0.972 / 0.970; tree prior
0.891 / 0.954 / 0.950; state prior 0.726 / 0.698 / 0.471; gain fault rows likewise); the caption gives the other normalisation's
residual-reuse values. The "0.86, 0.96, 0.92" reproduction line is the official script (their scoring) and is kept.
Appendix B: opening no longer refers to an "earlier version"; stale sentence on 48 image systems removed. Appendix G: opening
states how the pilot relates to the main text (gain level only, task as unit, T_R / T_O in main-text notation); "earlier
ranking study" / "six earlier tasks" / "within-file" reworded. Defined: harm AUROC, parents, K_1.
rn04 job 19831 was cancelled 2027-01-01 03:39 (before its 06:08 end); features and predictor checkpoints that existed only on
rn04 (42 ManiSkill image systems with odd index; 30 systems each of encb*/encmae*; 40 of imgbig) are gone; all evaluation dumps
(ab_*) are complete on rn05, ab_phys/ab_physd also on rn03.

## A108 (2027-01-01) Log-only baselines on the image systems (asked by the outside reading: "no log-only estimator on images")
scripts/sysimg_factual.py on rn03 (/scratch/hmn2q_cfrisk/sysimg240; the 296 of 340 development systems whose predictor
ensembles are stored there; the other 44 have dumps only), results/sysimg_factual.jsonl, run once. From held-out logged
episodes, readout coordinates: calibration slope (observed on predicted block increments; median 0.85, q10-q90 0.56-0.99) and
persistence (correlation of residuals of consecutive blocks; median 0.07, -0.10 to 0.27). Scores on the twin queries (median
over 296): model 0.021, reuse 0.506, (1, slope) 0.518 (above reuse 242), (persist, 1) 0.115, (persist, slope) 0.153; on the same
systems constants 0.558, alpha-only 0.570, TwinPrior 0.596, best 0.608. TwinPrior above the three rules on 288 / 293 / 293.
corr(slope, beta*) 0.36; corr(persist, alpha*) 0.17. Paper: two rows in Table 2 (dagger: 296 systems), one sentence in
"Adaptive residual transport", Appendix F "Log-only rules". Also: input counts worded uniformly in Section 3.

## A109 (2027-01-01) Coverage check: the prior abstains outside the source range (development, POST HOC w.r.t. the benchmarks)
scripts/sysimg_gate.py (results/sysimg_gate.json). Signature of a system = median over its queries of the six scale inputs
(logs and model only). If any of the six is outside the [min, max] of the source systems' signatures, residual reuse is used for
that system. No tuned threshold; the rule was written after the benchmark results were known, and after seeing that the
benchmarks sit at the 0th percentile of log(e_c/n_c) among the sources.
Benchmarks (range of all 340): fires on hand (-1.74), fetch (-2.04), cup (-1.98) and the iid variants (-1.78 to -2.06); source
minimum -1.72, so HandReach is outside by 0.02 only. Does not fire on hand_affine50 (-1.66), hand_affine100 (-1.64), hand_load
(-1.56). With the check: clean benchmarks = residual reuse (0.906 / 0.966 / 0.940 instead of 0.887 / 0.778 / 0.577); gain-fault
variants keep the prior (0.766 vs 0.728, 0.352 vs 0.151).
Cost: unseen tasks fires on 10/340 (all ten were improved by the prior, median +0.039): median 0.594 (0.596), above reuse 320
(330); worst loss unchanged (-0.233). ManiSkill 0/84. DINOv2-B 1/60, MAE 8/60, SigLIP 2 7/60 (medians 0.631 / 0.667 / 0.619 vs
0.638 / 0.674 / 0.623). Leave-one-value-out: H=1 53/77 (prior improves 45 of them; median 0.719 vs 0.730), H=32 8/50,
behaviour=low 10/97, disturbance=none 9/81, others <= 6.
The check is NOT part of the frozen method of the sealed series; it is reported as an optional safeguard. Paper: Section 5.5
"Published benchmarks", abstract (last sentence), limitations ("post hoc"), Appendix F "Coverage check".
Main-text trims to stay at 9 pages (no content removed from the appendix); Figure 3 at 0.9 linewidth.
Addendum A109: prior scored on all eleven benchmark dumps (results/cwm_prior_img.jsonl, name img340_ctx_all): check fires on 8 (prior below reuse on all 8, by 0.018-0.486), silent on 3 (affine50 +0.038, affine100 +0.202, load -0.040 = one miss).

## A110 (2027-01-01) Second outside reading (3/6 again); simpler rules; number of source systems (reanalysis)
Second fresh reviewer agent (tex only): overall 3/6. New main point: Proposition 1 is about the coupling of noise between
branches, but in all our systems the hidden disturbance is shared, so alpha* < 1 mostly reflects model and readout error;
theory and experiments concern different quantities. Also: weak models; small margin over simple rules; decisions; Prop. 3
untested for TwinPrior; presentation of appendices.
scripts/sysimg_simple.py (results/sysimg_simple.json), 340 development systems, unseen tasks, readout (TwinPrior 0.599 in this
run; Table 2 has 0.596 from another subsample of source queries):
 constants for the target's block length 0.567 (above reuse 314; prior above them on 271, +0.016);
 trees on the eight system-level inputs only (one pair per system and family) 0.597 (above reuse 332; full prior above on 182,
 +0.001) -> PER-QUERY INPUTS ADD NOTHING on image models; the prior is a map from a system's log signature to coefficients;
 full prior averaged per system and family 0.593.
 Sources subsampled to K = 17 / 34 / 68 / 136 (three draws): prior 0.580 / 0.581 / 0.590 / 0.595, above reuse 300-316 / 311-313 /
 319-324 / 326; constants 0.549-0.554 at every K. (Proposition 3 checked for TwinPrior.)
Paper: Section 5.2 "Constants and where they stop" (two sentences), contribution 3, limitations (shared disturbances: alpha* < 1
reflects model and readout error; gain-fault 0.35 vs 0.58 own twins), Appendix F "Simpler rules and the number of source
systems". Conclusion folded into the last paragraph. Removed from the main text for space: the "ten exceptions" sentence, the
state-trained constants sentence (0.37 / 0.58), the alpha = 0 control sentence (all still in the appendices).
Open from the second reading: varied-coupling population; strong-model regime; closed-loop selection; appendix restructuring
(App. F subsections, App. G shortening); several small number mismatches listed in the agent's report (mean-gain ratio 1.52 vs
1.63; alpha=0 control populations; Table tab:axes_mlp header).

## A112 (2027-01-01) Is there a richer cross-system method? Two exploratory tests, both NEGATIVE
User: the method is too incremental; wants a new method or a new question. Tests on the 340 development systems, feature space:
(1) A linear operator shared by all systems, t ~ A r + B c (768 -> 384, ridge, fitted on source-system twins, five task folds;
    scratchpad script, not kept): median 0.324-0.327 for ridge 1e-3..1e-1, two source constants from the same rows 0.327,
    residual reuse 0.168. No directional structure in what is shared.
(2) scripts/twin_head.py (results/twin_head.jsonl), rn03: an MLP head shared by all systems trained on source twins,
    t_hat = r + c + g(z, a, a', logged increment, model predictions); fold 0 (65 targets, 231 sources, 370k rows, 20 epochs):
    held-out tasks 0.229 (full inputs), 0.229 (no actions), 0.227 (no state features), 0.213 (r and c only) against residual
    reuse 0.161 and two source constants 0.326 on the same fold; training loss fell to 0.28 (reuse 0.73): it fits the source
    tasks and does not transfer. With A100 (richer maps with the target's own twins: +0.01 to +0.02) three checks now say the
    two scalars are close to what transfers in this setting.
Observation for a possible new question (existing results): by behaviour data, factual held-out R2 / counterfactual model-alone
R2 / beta* (support family): expert-like "low" 0.54 / -0.11 / 0.19; mixed 0.50 / 0.07 / 0.72; high noise 0.35 / 0.09 / 0.86;
random 0.21 / 0.14 / 0.92. The better the predictor fits its logs, the less of its predicted action effect holds.

## A111 (2027-01-01) Varied coupling: twin branches that share only part of the step disturbance (development)
data/make_systems_img_cpl.py (20 specifications with step disturbances x unshared share 0 / 0.5 / 1; identical factual logs
within a specification), field "unshared" in data/collect_sysimg.py (twin branch: sqrt(1 - l^2) xi + l xi'); rn05
/var/tmp/cfrisk/imgcpl, 60 fits, 0 failures; prior of the 340 development systems unchanged (pop_transfer, name coupling).
Medians over 20 systems per level (alpha* / beta* / model / reuse / constants / alpha-only / prior / best):
 share 0:   0.78 / 0.72 / 0.097 / 0.587 / 0.618 / 0.636 / 0.641 / 0.668; prior above reuse 19/20
 share 0.5: 0.78 / 0.71 / 0.142 / 0.572 / 0.628 / 0.629 / 0.630 / 0.656; 19/20
 share 1:   0.70 / 0.73 / 0.135 / 0.459 / 0.531 / 0.531 / 0.568 / 0.587; 20/20
Paired alpha*(0) - alpha*(1): median 0.095 (range -0.03 to 0.28); at strength 0.6: 0.78 -> 0.67, reuse 0.608 -> 0.398.
-> Removing ALL sharing of the step disturbance lowers alpha* by about 0.1 only: in these systems the surprise that carries
over is mostly model error common to the two actions, not exogenous noise (the second outside reading was right). The prior,
whose inputs are identical for the three versions, stays within 0.02 of the best constants. Not yet in the paper (the user is
deciding on the direction of the project).

## A113 (2027-01-02) Pilot: can log-only changes of the recipe strengthen the image predictors? (negative)
Reviewer point "weak world models". 25 development systems (every 12th with a stored fit), one seed, same data, split and
checkpoint selection as A93 (scripts/strong_pilot.py, rn03): official recipe; weight decay 0.01; a closed-form linear map of
(features, action block) with the official network on its residual; both. First 8 systems complete at the time of writing:
effect correlation 0.389 / 0.38 / 0.385 (official / linear+network / both), model-alone increment R2 0.21 / 0.18 / 0.18; weight
decay changes nothing (same selected step). Checkpoints are selected at step 400-3000 of 20,000 with held-out loss 0.4-0.85
of the displacement variance: the predictors are limited by what 360 episodes determine in feature space, not by the recipe.
Decision (mine): no recipe change; address the point with systems in which the official predictor is informative (A114).

## A114 (2027-01-02) Long-block systems: the regime where the predictor is informative (design written before the run)
In the development population the predictor alone explains a median 0.34-0.6 of the counterfactual increment at H >= 16 and about
nothing at H <= 4. 80 new systems with H in {16, 32} (data/make_systems_img_str.py, seeds 8400+i, random seed 20270109), other axes
drawn as before, official recipe. Evaluation, once, no thresholds: the prior trained on all 340 development systems, unchanged
(scripts/pop_transfer_eval.py); reported against the model, residual reuse, source constants, alpha-only and the target's best
coefficients, overall and by model-alone R2 (< 0.2, 0.2-0.4, 0.4-0.6, > 0.6). Whatever comes out is reported.

A113 final (24 systems): effect correlation 0.374 official, 0.347 linear+network, 0.341 both, 0.339 linear only; model-alone
increment R2 0.127 / 0.097 / 0.080 / 0.108. No variant strengthens the predictor. Negative.

## A115 (2027-01-02) Counterfactual prediction sets (user's candidate method part): keep/drop check, DROPPED
PROTOCOL_CPS.md (criteria committed in 9450d35 before the run). Two of four criteria fail: the log-only set already covers
0.801 (threshold < 0.80), and deciding with the lower bound keeps only 30% of the realised gain (threshold 50%), although the
harmful share falls from 0.43 to 0.16. Coverage (0.894) and width (70% below a constant-width reuse set) pass. Not in the paper.

## A116 (2027-01-02) Is the carried-over surprise mainly readout error? Outcome definitions (development; reviewer point)
scripts/sysimg_clean.py, sysimg_rho0.py, sysimg_clean_inc.py; task folds with seed 0; same learner; inputs recomputed per version.
Versions (median R2 model / reuse / source constants / alpha-only / beta-only / prior / best):
- physd (readout of logged and twin frame; paper's space), 338: 0.049 / 0.509 / 0.554 / 0.572 / 0.553 / 0.601 / 0.608; prior > reuse 328, > constants 301.
- phys (logged outcome read out, twin = simulator state), 338: 0.002 / 0.109 / 0.174 / 0.148 / 0.162 / 0.177 / 0.206; 310, 249.
- clean (logged and twin = simulator state, prediction = readout of the predicted frame), 338: 0.002 / 0.747 / 0.762 / 0.757 / 0.799 / 0.781 / 0.810;
  237, 235. Here the surprise is dominated by the readout error of the starting frame, which both branches share (its power is 3.5 times
  the readout-space surprise at H=1), so reuse is nearly perfect (0.995 at H=1): not a fair physical test.
- inc (PHYSICAL INCREMENTS: predicted change = readout(predicted frame) - readout(starting frame); logged and twin outcome = true change
  of the simulator state), 296 systems with a stored readout: 0.012 / 0.613 / 0.633 / 0.657 / 0.713 / 0.688 / 0.733; prior > reuse 252
  (median +0.038), > constants 244 (+0.029), > alpha-only 215; alpha* 0.92 (0.99 at H=1), beta* 0.52 (0.18 expert-like data).
  By block length reuse -> prior: 0.948 -> 0.964 (59/77), 0.616 -> 0.734 (85/91), 0.514 -> 0.596 (64/72), 0.470 -> 0.555 (38/49), 0.372 -> 0.430 (6/7).
  Expert-like data: 0.312 -> 0.588 (79/85). Learned beta alone (0.713) is above the full prior (0.688).
Reading: in readout coordinates part of alpha* < 1 is measurement (readout) error of the outcome frames (alpha* 0.75 vs 0.92 in physical
increments). The improvement over reuse and over constants survives in physical increments, where it comes from the effect coefficient.
Two systems (img0330, img0331) are left out of the simulator-coordinate versions: float16 overflow in their stored dumps.

A114 addendum (written 2027-01-02 before any A114 fit finished evaluation): the 80 long-block systems are also scored in physical
increments with the prior trained on the 296 development systems in that space, once, no thresholds.

A114 result (2027-01-02; one evaluation, no thresholds, prior frozen and trained on the development systems only):
80 fits, 0 failures (36 systems with H=16, 44 with H=32).
- Readout coordinates (`results/pop_transfer.jsonl`, name `longblock`): medians model 0.484, reuse 0.511, source constants 0.511,
  beta-only 0.533, alpha-only 0.599, TwinPrior 0.591, best constants 0.615. Prior above reuse 72/80 (+0.059 [+0.044,+0.093]),
  above constants 74, above alpha-only 45. Model R2 >= 0.4 on 49 systems; prior above reuse on 41 of them. Feature space: prior
  0.337 vs reuse 0.096 (80/80).
- Physical increments (`results/str_inc_eval.json`, `scripts/str_inc_eval.py`; prior trained on the 296 development systems in
  that space): model 0.243, reuse 0.348, constants 0.285, alpha-only 0.384, beta-only 0.398, prior 0.428, best 0.451; prior above
  reuse 66/80 (+0.033), above constants 67, above alpha-only 45; model >= 0.4 subset (18): 0.623 -> 0.661 (16/18).
- Pooled strength figure (`scripts/paper_fig_strength.py`, 720 systems, the 180 other-encoder systems reuse 120 sets of episodes):
  prior above reuse 233/233, 166/167, 108/112, 94/112, 83/96 for model R2 <0, 0-0.2, 0.2-0.4, 0.4-0.6, >0.6; median differences
  +0.107, +0.084, +0.066, +0.058, +0.035. Counting sets of episodes once: model R2 >= 0.4 on 150 systems, prior above reuse on 128.
Reading (mine): the improvement over residual reuse survives with competent predictors but is smaller, and on these systems
learning alpha alone is as good as the full prior (0.599 vs 0.591); the paper says both.

## A117 (2027-01-02) Log-only rules from the readout error of the logged frame (review round 1)
Development image systems, readout coordinates, 338 systems (`scripts/wiener_logonly.py`, `results/wiener_logonly.json`). The logged
state is in the logs, so rho = readout(logged next frame) - logged state is factual. Rules without twins: (i) alpha = clip(1 -
|rho|^2/|r|^2, 0, 1), beta = 1; (ii) surprise against the logged state, alpha = beta = 1; (iii) as (ii) with alpha = projection of the
readout surprise on the state surprise. Result: the readout-error power is a median 1.66 times the surprise power (the readout errors
of the logged frame and of the predicted frame largely cancel in r), so rule (i) sets alpha = 0 on 226 systems and scores a median
0.077; (ii) -0.463; (iii) 0.227; residual reuse 0.509, source constants 0.554, prior 0.601. Above residual reuse on 74, 10 and 81
systems. Reading (mine): the part of the surprise that fails to carry over is the part of the readout error NOT shared by the logged
and the twin frame, and the logged frame alone does not say how large that part is.

## A118 (2027-01-02) Physical increments on all development systems (written before the run)
Review round 1: the 296 systems with a stored readout miss 43 of the 50 systems with 32 steps per block (their readouts were on
rn04, cancelled early on 2027-01-01). Features and episodes of all 340 exist. Plan: refit predictor ensemble and readout for these 44
systems with the unchanged script and seeds (`data/systems_img_refit44.json`, bases rn05 /var/tmp/cfrisk/img44_{a,b}), compute the
starting-frame readout error with the new readout, and report physical increments on all systems (the two systems whose simulator-
coordinate dumps overflow float16 stay out unless the refit avoids it). The readout-coordinate column keeps the original dumps. No
thresholds; one evaluation; whatever comes out replaces the 296-system column. Extra rows computed in the same run: constants per
block length, system-level inputs only.
- 2027-01-02: model-alone R2 by block length in the main text (0.14/0.26/0.36 at 8/16/32 steps) did not match results/sysimg_coef_physd340c.json (pooled over families, readout coordinates: -0.008, -0.008, 0.192, 0.430, 0.488 for 1/4/8/16/32 steps; 68 systems >= 0.4); corrected to 0.19/0.43/0.49. Origin of the old numbers not found.

A118 result (2027-01-02): all 44 systems refitted (0 failures); two (img0330, img0331) still overflow float16 in simulator
coordinates and stay out -> 338 development systems in physical increments (base rn05 /var/tmp/cfrisk/devinc; 296 original dumps +
42 refits). Unseen tasks, five folds, `scripts/inc_simple.py`, `results/inc_simple.json` (names inc338, physd338):
- Physical increments, medians: model 0.025, reuse 0.581, log-only disagreement rule 0.597, two source constants 0.588, constants
  per block length 0.601, (1,0) 0.439, (1,0.5) 0.565, alpha-only 0.625, beta-only 0.661, system-level inputs only 0.667, TwinPrior
  0.659, best constants 0.688. TwinPrior above reuse 286/338 (+0.042 [0.030, 0.053]), above constants 278 (+0.032 [0.024, 0.036]),
  above per-block constants 270 (+0.030 [0.023, 0.035]), above the disagreement rule 276 (+0.036 [0.024, 0.048]), above alpha-only 240
  (+0.009), above beta-only 168 (0.000 [-0.002, 0.002]), above system-inputs-only 168 (0.000).
- By block length (1, 4, 8, 16, 32): reuse 0.948, 0.616, 0.514, 0.469, 0.361; prior 0.964, 0.727, 0.594, 0.528, 0.430 (above reuse
  60/77, 85/91, 64/72, 40/50, 37/48); beta-only 0.978, 0.758, 0.581, 0.494, 0.384 (prior above it on 3, 41, 52, 36, 36); alpha-only
  0.951, 0.643, 0.564, 0.531, 0.427 (prior above it on 55, 77, 48, 32, 28). Best constants of each system: median alpha* 0.99, 0.93,
  0.85, 0.76, 0.61 and beta* 0.24, 0.47, 0.77, 0.94, 1.02. Model alone >= 0.4 (30 systems): reuse 0.623, prior 0.675 (25/30).
- Readout coordinates on the same 338: reuse 0.509, disagreement rule 0.511, constants 0.554, per block 0.567, system inputs only
  0.596, alpha-only 0.572, beta-only 0.553, prior 0.600, best 0.608; alpha*, beta* by block length 0.86/0.23, 0.76/0.49, 0.68/0.74,
  0.61/0.93, 0.54/0.96.
Reading (mine): in physical increments too the share of the surprise that carries over falls with the block length (0.99 -> 0.61)
while the predicted effect becomes trustworthy (0.24 -> 1.02), so beta-only wins on short blocks and alpha-only on long ones; the
two-coefficient prior is level with the better of the two overall and is not above the system-level-inputs-only map.

## A119 (2027-01-02) Published benchmarks in physical increments; widening the sources (development, post hoc)
`scripts/cwm_ab_inc.py` (dumps rn05 /var/tmp/cfrisk/cwm/outputs/ab_inc), `scripts/cwm_prior_inc.py`, `scripts/cwm_prior_inc_loso.py`,
`results/cwm_ab_inc.jsonl`, `results/cwm_prior_inc.jsonl`.
- Benchmarks scored as physical increments: best coefficients and residual reuse barely change (hand a* 0.93 b* 1.28 reuse 0.909;
  fetch 0.99 / 1.16 / 0.971; cup 0.98 / 1.27 / 0.945; affine50 a* 0.73, affine100 a* 0.00).
- Prior trained on the 338 development systems in physical increments, zero-shot: hand 0.886, fetch 0.861, cup 0.657 (system-level
  map 0.837, 0.862, 0.668); below residual reuse on the same 9 of 11 datasets; above on the two gain-fault variants (0.776 vs 0.738,
  0.303 vs 0.129). Predicted alpha 0.58-0.78 against a* 0.93-0.99: the loss is an under-predicted surprise coefficient. The system-
  level medians of the benchmarks are inside the source range on most datasets, so the range check does not explain it.
- Leave one simulator out, other simulators' benchmark datasets added as sources: hand (+4) prior 0.881 / map 0.872 vs reuse 0.909;
  fetch (+9) 0.969 / 0.976 vs 0.971; cup (+9) 0.856 / 0.922 vs 0.945. Narrows the loss, does not remove it.
Reading (mine): our population has no system with a competent one-step model whose surprise is mostly a shared disturbance; the
benchmarks are exactly that, and there the coupling (rho) decides alpha* (0.93 on hand, 0.00 on its gain-fault variant).

## A120 (2027-01-02) External test on BlueROV: FAILED; post hoc observation on constants between benchmark simulators
Pre-registered in PROTOCOL_EXT.md (tags ext-protocol-1, 1a). Result: the system-level map trained on our 338 systems plus the eleven
HandReach/FetchReach/Ball-in-Cup datasets is below residual reuse on BlueROV at all three data sizes (-0.156, -0.083, -0.039); E1
and E3 fail, E2 passes. Numbers in PROTOCOL_EXT.md.
Post hoc (after the scoring; not a test): two constants fitted on the other benchmark simulators transfer to BlueROV (0.815 -> 0.884,
0.908 -> 0.951, 0.945 -> 0.969) and, leaving one simulator out, to 9 of 10 datasets of the three earlier simulators.
Reading (mine): calibration by twins transfers between systems of the same kind (the published simulators among themselves; our
Meta-World systems among themselves), and the learned map does not bridge the two kinds: with 11 benchmark-type systems among 349
sources the trees still answer with the coefficients of our population. The paper's claim must be limited accordingly.
