# HANDOFF: cf_risk — factual-only detection of untrustworthy counterfactuals (rn03)

For: the Claude Code session on kc-sse-ml-rn03 (repo `~/cfrisk/`). Written 2026-12-15.
Full design (Chinese): `DESIGN_zh.md` next to this file. huan has said you may iterate on your own and advance gate by gate; installs still need his yes (rule 4). Nothing here is a final result. Numbers marked "pilot" were run today with tiny numpy models; numbers marked "guess" are estimates.

## 0. Context in eight lines
- Residual reuse (Balestriero, LeCun, Varaku, "Counterfactual World Models", arXiv 2611.24778; full text at `/mnt/project-files/cf_research/input/counterfactual_jepa_2611.24778.txt` on the project share; ask the coordinator if you cannot see it): T_R = y_obs + mu_hat(z,a') - mu_hat(z,a).
- Its error splits exactly (paper eq. 16): R_RR = tr Var(Delta) + ||e_Delta||^2, Delta = Y(a') - Y(a) under the SAME disturbance. The interaction term is NOT identified by factual data (thm 2.2); factual laws only bracket it: lower sum_j (sd_j(a') - sd_j(a))^2 (<= per-coordinate W2^2), upper (sigma(a) + sigma(a'))^2. Both are attainable.
- Question: with only factual logs at deployment, can we flag per query which counterfactuals are untrustworthy, and fall back to mu_hat(z,a') or abstain?
- Main method: **MetaCFR**, a detector trained on systems where twin ground truth exists (TwinWorld mechanisms, other robot tasks) and applied to a held-out system using only its factual features (features log-transformed and rank-normalised within each system). Leave-one-task-out on robots is the real test.
- Pilot finding that drives the design: on TwinWorld the trivial score ||a' - a|| was best in 104/120 cells (mean AUROC 0.86 for the top-20% risk queries) vs ensemble contrast disagreement 0.80, hand-built combination 0.79, interaction lower bound 0.70. MetaCFR leave-one-mechanism-out: +0.014 AUROC over ||a'-a|| on average (lam0 +0.017, lam0.5 0.000, lam1 -0.017, wall +0.024, rot +0.044). **||a'-a|| and ||c_hat|| are must-beat baselines.**
- Switching between T_R and T_O by estimated risk was 1-15% WORSE than the better fixed choice; perfect switching would gain 10-15%. Conformal upper bound: coverage >= 0.995 on in-distribution queries (alpha 0.1), ~50x loose; 0.82 on flipped actions.
- Sister project cfnoise (~/cfnoise on rn00) owns noise-floor estimation and active learning. Do not use rn00 or its GPUs, do not edit ~/cfnoise. You may read its files.
- Robot tasks and data recipe: `~/CALVERP_SPEC.md` (shared /home). Sims are deterministic given full state; the "disturbance" is hidden state (velocities, controller state). So twin branches are exact: restore full state, run a and a' (4-step action chunks, action dim 28, state dims 23-54).

## 1. Ground rules
1. Repo `~/cfrisk/` (already `git init`; git identity still pending from huan: commit locally with a placeholder only if he says so, otherwise keep files uncommitted and record the hash as null). Every run records the git hash.
2. Seeds 20-29 are held-out evaluation seeds. Never use them for tuning, probing or development (`cfrisk_synth.py` refuses them without `--heldout`). Dev seeds 0-9.
3. Every run appends one JSON line (config, metrics, wall time, GPU name, git hash) to `results/*.jsonl`. No result lives only in a log.
4. Installs: before installing anything (pip/conda/apt, simulators, datasets), show huan the exact package list and wait for his yes. Do not change drivers or CUDA. The `qcpu` env (Python 3.11, torch 2.8.0+cu128, numpy 2.4, scipy, pandas, matplotlib) is usable as is. No scikit-learn: write metrics yourself (they are in `cfrisk_synth.py`).
5. Slurm job 19707 ends 2026-12-22 11:53. Everything long must be resumable: split work into small jobs (one task x seed x stage), write results line by line, skip work whose jsonl line already exists. Tell huan by 12/20 that the job needs renewing.
6. Big files under `/var/tmp/cfrisk/` (719 GB free); `/scratch` has only 38 GB.
7. Gate thresholds in section 5 are fixed. Do not change them after seeing results. Report pass/fail with numbers, including failures.
8. Anything you had to assume goes in `ASSUMPTIONS.md`.

## 2. Files you receive (`/mnt/project-files/cf_risk/code/`, copy into `~/cfrisk/`)
- `cfrisk_synth.py` (numpy only): TwinWorld copied from cfnoise plus mode `rot` (additive noise rotated by an action-dependent angle: factual laws identical for all actions, coupling changes, i.e. an interaction no factual statistic can see); RFF ridge ensembles; per-coordinate variance model on cross-fitted residuals; all factual features; exact twin truth and MC decomposition (interaction vs contrast); metrics: AUROC (top-20% query risk, top-20% event error, "RR worse than OI"), Spearman, normalised AURC, switching error, conformal coverage/tightness, interaction-only AUROC. `--dump_dir` saves per-query features and targets.
- `run_day1_synth.sh [OUT] [SEEDS]`: 36-run sweep (5 mechanisms x 2 policies x 3 seeds + p in {1,4,8}), 4 processes, ~10 min on 4 cores.
- `summarize.py IN.jsonl`: markdown tables.
- `meta_lomo.py DUMP_DIR --group {mech,family,policy}`: MetaCFR leave-one-group-out (linear ridge on rank features + pairwise products).
- Pilot outputs in `/mnt/project-files/cf_risk/results/` (for comparison only).

## 3. Target repo layout
```
cfrisk/
  envs/        twinworld.py (from cfrisk_synth.py, + strong-contact variant)  robomimic_env.py  maniskill_env.py
               # each robot env: get_full_state(), set_full_state(), obs(), step_chunk(a) -> obs, contact count
  data/        collect.py (spec recipe: demos + perturbed rollouts, store FULL states alongside obs)  queries.py
  models/      world_model.py (MLP 3x512 SiLU predicting s'-s, ensemble E=5)  var_head.py
  truth/       twins.py (event-level exact Y(a'))  hidden_mc.py (approximate query-level risk)
  features/    factual.py (all features of DESIGN 3.1, no twin access)
  detect/      meta.py (MetaCFR, LOSO)  baselines.py  decide.py (switch / abstain)  conformal.py
  eval/        metrics.py
  scripts/ configs/ results/ tests/
PROTOCOL.md  ASSUMPTIONS.md  AUDIT.md
```
Hard rule for the code: `features/` and `detect/` must never import from `truth/`. Add a test that greps for it.
Robot env wrappers: cfnoise needs the same save/restore + twin interface. huan has not yet decided whether to share one package (see DESIGN 15.1). Until he does, write your own in `envs/`, keep the interface minimal, and do not edit cfnoise.

## 4. Plan

### Day 1 (12/15-16)
1. **AUDIT.md (CPU, ~20 min):** nvidia-smi, CPU core count, RAM, disk on /var/tmp and /scratch, qcpu env versions, simulator presence (`python -c "import robosuite, robomimic, mani_skill"`, expected to fail). Send huan the install list for RoboMimic (robomimic, robosuite at the version robomimic pins, mujoco) and ManiSkill3 (mani_skill); wait.
2. **Reproduce the pilot (CPU):** `bash code/run_day1_synth.sh results/day1_synth.jsonl 0 1 2`, then `summarize.py`. Check against DESIGN section 0 / this file section 0 (same seeds, same code: numbers should match closely; if not, find out why before going on).
3. **Dump + MetaCFR (CPU):** rerun the p=2 configs with `--dump_dir /var/tmp/cfrisk/dump_np --tag day1_dump` for seeds 0-4; `meta_lomo.py --group mech|family|policy --out results/meta_np.jsonl`.
4. **Strong-contact TwinWorld:** today's `wall` config has an interaction share of only ~1%, too weak. Add a variant where contact changes the action response (e.g. friction/stick when within distance of the wall, or an elastic bounce whose impulse depends on velocity), check `share_interaction` >= 0.3 on queries near the wall, and add it as mechanism `contact`.
5. **torch port (G0):** replace RFF ensembles with MLP ensembles (E=5, 3x256 SiLU, AdamW 1e-3, bootstrap, predict increment), same interface; keep RFF as `--backend rff`. Reproduce the direction of the pilot.

### Gate G1 (12/17), synthetic, torch backend
Run p=2, both policies, dev seeds 0-4, mechanisms {lam0, lam0.5, lam1, wall, rot, contact}, all 4 query families, with dumps; then MetaCFR leave-one-mechanism-out.
Pass if (a) MetaCFR mean AUROC (top-20% query risk) over held-out mechanisms >= act_dist + 0.02, and higher on >= 3 of the held-out mechanisms; (b) conformal `cov_abs` >= 0.89 on `support` queries in every cell; (c) on `rot`, the TRUE-law lower bound (score `ilo_true`, computed from Monte Carlo laws; diagnostic only, never a feature) has AUROC against the top-20% per-query interaction RATIO (`auroc_top20_rho`, interaction / Var Y(a')) in [0.45, 0.55] (correctness check). Pilot: 0.47-0.53. Note it is NOT at chance against the absolute interaction (0.81), because noisier states also have larger interaction; that is legitimate factual information, so the blind-spot check must use the ratio.
Leak to avoid everywhere (found today): when estimating the two marginal laws by Monte Carlo, draw them independently. With shared disturbance draws, the sample sds differ only through the coupling and the "factual" bound leaks the interaction (rot: 0.90 before the fix).
If (a) fails: main method downgrades to `rankavg` for robots; continue, G3 decides. If (b) or (c) fails: it is a bug; fix before anything else.

### Days 2-7 (12/16-12/21), CPU-heavy, after install approval
- Robot envs with `get/set_full_state`, test: restore + replay the same chunk reproduces the logged next obs (< 1e-5) for 100 random logged states per task. Report whether each task is natively stochastic.
- Regenerate data per `~/CALVERP_SPEC.md` recipe (its gen_data.py / gen_ms.py; read them, do not run them in place on another machine's paths) with our own seeds into `/var/tmp/cfrisk/data/<task>/seed<k>/`, storing full sim states. Do not copy rn05's /var/tmp data without asking huan.
- Query sets per task and seed: 20k events (guess; reduce if sims are slow), families support / local / uniform / flip / planner (CEM candidates from the learned model). Twin truth: event-level exact Y(a') for every query. Query-level approximate risk on a 2k subset via hidden-state MC (32 samples: perturb velocities with scale estimated from data, or near-identical-obs neighbours); label it approximate.

### Gate G2 (~12/26), robots, dev seeds 0-2
Pass if: 6/6 tasks reproduce replay (< 1e-5); on >= 3/6 tasks the top-20% events carry >= 50% of the total RR error AND RR beats OI on average.
Fail on replay: fix sims. Fail on the rest: RR is not trustworthy on these tasks overall; report to huan and propose reframing ("when to fall back") or stopping.

### Weeks 3-4 (12/29-1/9)
All baselines of DESIGN section 7 (incl. Lei & Candes-style conformal interval width), MetaCFR leave-one-task-out (train on TwinWorld + 5 tasks, test the 6th), decision layer (fixed-coverage selective prediction; learned switch classifier, thresholds chosen on training tasks only), conformal (absolute, normalised, weighted for off-support). Equal tuning budget: <= 8 configs per method, dev seeds only, chosen on training tasks.

### Gate G3 (~1/9), dev seeds 0-9
Pass if MetaCFR beats the best single factual score (any of act_dist, contrast_norm, ens_contrast, ens_pred, knn, sig2_ap, robs, ilo_*) by >= 0.03 AUROC (top-20% EVENT error) on >= 4/6 tasks AND has lower nAURC on >= 4/6.
Fail: stop the main-method claim, write the analysis results up, tell huan; no new GPU work on this line without his say.

### Then: freeze PROTOCOL.md + git tag (~1/18), held-out seeds 20-29 (1/19-2/1), G4 (~2/1): P1 significantly positive (paired t + Holm over 6 tasks) on >= 3/6, none significantly negative.

**Abandon:** if G1(a) and G3 both fail, stop the project and hand the GPUs back to cfnoise.

## 5. Compute guesses
GPU need is small (state MLPs; guess < 300 GPU-hours total). Twin truth and data regeneration are CPU-bound; measure per-task sim speed on day 2 and size the query sets accordingly. Run 4-8 small GPU jobs per A6000.

## 6. What to send back each day
A short markdown summary huan can read in the app: what ran, the key tables (AUROC per score per mechanism/task, MetaCFR minus best single, switching errors, conformal coverage), gate verdicts with numbers, measured run times, failures and what you changed, installs done with versions, open questions for huan, and tomorrow's plan. Keep raw jsonl; never summarise away negative results.

## 7. Open questions for huan (ask, do not guess)
1. git identity for `~/cfrisk`.
2. Approve the simulator install list.
3. Share robot env wrappers with cfnoise or not (DESIGN 15.1).
4. Renew the Slurm job before 2026-12-22 11:53.
