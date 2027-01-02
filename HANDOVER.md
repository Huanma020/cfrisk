# Handover 2027-01-02 (branch `paper-v2`): take over on rn03

Written from rn05 (job 19891, ends 2027-01-03 17:47:02). A new session should work from rn03.

## Allocations (squeue 2027-01-02)
- rn05: 19891 to 2027-01-03 17:47:02; 19849 to 2027-01-03 08:55:54 (usable again since 2027-01-02).
- rn03: 19943 to 2027-01-04 22:46:27. From a login shell: `srun --jobid=19943 --overlap -N1 -n1 -c N bash -c "..."`; inside an rn03 session commands run directly.
- 19993: pending, `squeue --start -j 19993` gives no start time (ReqNodeNotAvail, reserved for maintenance). After 2027-01-04 there may be no GPU: run GPU work first.

## Branches (all pushed to origin)
- `main` (dcfb118): paper before 2027-01-02; fallback, untouched.
- `paper-v2`: current work. Paper = `paper/main.tex` + `paper/appendix.tex` (appendix in its own file). Build: `bash paper/check.sh` (main text must end on page 9). On rn03 the TeX toolchain is at `/var/tmp/cfrisk/texenv` (same path as rn05).
- `pseudotwin`: dropped keep/drop test (pt/REPORT_step2.md).

## State of the paper (2027-01-02 evening; details in ASSUMPTIONS.md A113-A120, REVIEW_1228.md)
- Title "Calibrating Counterfactual Transport of World Models Across Systems". Primary outcome = physical increments (338 development
  systems: model 0.025, residual reuse 0.581, TwinPrior 0.659, best constants 0.688; prior above reuse on 286, paired median +0.04).
  The map with the eight system-level inputs alone is level with the full prior (0.667); one learned coefficient is level within one
  block-length regime. All of this is said in the paper.
- P4 pre-registered series in physical increments (PROTOCOL_PHYS.md, tag phys-protocol-1, `results/phys_score.jsonl`, ONE-SHOT, never
  rerun): all six criteria hold (prior above reuse on 75/100, exactly the threshold). Unfavourable parts are in the paper (model>=0.4:
  0.615 vs 0.638).
- External pre-registered test on BlueROV (PROTOCOL_EXT.md, tags ext-protocol-1/1a, `results/ext_score.jsonl`, ONE-SHOT, never rerun):
  FAILED E1 and E3 at all three data sizes. Written into abstract, Section 5 "Published benchmarks: where the calibration stops",
  limitations and Appendix "Pre-registered external test on BlueROV". Post hoc (labelled as such): two constants fitted on the other
  three published simulators are above residual reuse on BlueROV.
- A117 log-only readout-error rules: fail. A119 benchmarks in physical increments: prior below reuse on 9/11; cause = under-predicted
  alpha. A115 prediction sets and the pseudotwin test: dropped (criteria failed).
- Reviews: three reviewers, fixed prompt `reports/review_prompt.txt`, median counts, target median >= 4, every score in REVIEW_1228.md.
  Rounds 1 and 2: 3/3/3. Round 3 (commit 5969878): see REVIEW_1228.md. Do not change the prompt, pick reviewers or delete negatives.
- Build: `bash paper/check.sh` must print "endmain page: 9". Python for scripts: `~/envs/cfrisk-gbdt/bin/python`.

## Data
Home is nearly full (quota 51.2 GB, about 1 GB free). Write nothing large to home.
rn03 `/scratch/hmn2q_cfrisk` (shared disk, only about 1.2 GB free on 2027-01-02; `/var/tmp` on rn03 about 1.5 GB free; nothing large
fits, and nothing may be deleted to make room without the user):
- `sysimg240` = development base (data, feat, fits with readout for 296, ab_feat/ab_phys/ab_physd for 340); `s3`, `msimg`, `encb*`,
  `encmae*`, `imgbig` (ab_phys, ab_physd); `imgcpl`; CWM venv `cwm/venv`, HF cache `cwm/hf` (`HF_HUB_OFFLINE=1`).
- `a114_a116` (2,382 files): long-block systems' dumps and the A116 derived dumps.
- `p4_a118` (770 files): P4 and the 44 refits (ab_phys, ab_physd, rho0) and `devinc/ab_inc` = the 338 development systems in physical
  increments. With these every number of the physical-increment tables can be recomputed on rn03 (`scripts/inc_simple.py`; do NOT
  rerun `scripts/phys_score.py` or `scripts/ext_score.py`).
Lost with rn05 on 2027-01-03 (not copied, no room): features, fits and episode data of P4, the 44 refits, the long-block systems and
BlueROV; CWM outputs incl. `ab_inc` of the benchmarks (`results/cwm_ab_inc.jsonl`, `results/cwm_prior_inc.jsonl` keep the numbers).
New GPU experiments on rn03 therefore have to regenerate data, and disk is the limit before GPUs are.

## Open items
- Reviewer requests not done: ManiSkill/encoders/coupling rescored in physical increments (their fits are on rn03 for msimg/enc*,
  the coupling fits are not); ridge or one-feature baselines on the eight system-level inputs; effect-level R2.
- Racetrack, Push-T and PassWater of the published benchmark need installs/downloads: ask the user first.
- rn03 ends 2027-01-04 22:46; job 19993 is pending with no start estimate (`squeue --start -j 19993`). GPU work first.

## Rules in force
One-shot results (`results/pop_score.jsonl`, `results/img_score.jsonl`, `results/phys_score.jsonl`, `results/ext_score.jsonl`) are
never rerun or deleted and sealed data are not used for new analyses; thresholds are never changed after results; no installs or
downloads without approval; other projects' directories untouched (on rn03: `/var/tmp/mi3dr_*`, `/scratch/mi3dr_*`); only copy, never
delete to make room; negative results are written down; main text at most 9 pages; `main` stays as the fallback.

---

# Handover: rn00 expires 2026-12-28 16:13 CST (written 12:20 CST from rn00)

The Claude session that wrote this ran on rn00 (job 19816). Everything below was launched from rn00 with
`nohup setsid srun --jobid=<job> --overlap -N1 -n1 ...`, so the srun client processes live on rn00 and the steps on
rn04/rn05 end when rn00's job ends. Nothing has to be deleted or cancelled; restart commands skip finished work.

## Running at 12:20 (all on rn04, job 19831; clients on rn00)
1. ManiSkill population collection (A83): `scripts/aux/sysms_collect.sh`, 63 systems, 28 in parallel, about 65 min each
   (started 11:26, first wave done about 12:40, all about 15:00-15:15). Output `~/cfrisk_data/sysms/data/ms0NN.npz`,
   logs `logs/sysms/ms0NN.log`, one JSON line per finished system in `results/sysms_collect.jsonl` (replay_maxdiff must be 0).
   ms000 runs as a separate command (collect, then sys_ab).
   Restart (skips systems whose .npz exists; must run on rn04, PPO checkpoints are in rn04:/var/tmp/cfrisk/maniskill):
   `nohup setsid srun --jobid=19831 --overlap -N1 -n1 bash scripts/aux/sysms_collect.sh > logs/sysms_collect.log 2>&1 < /dev/null &`
2. World model + alpha-beta dump for those systems: `scripts/aux/sysms_gpu.sh` (waits for each data file; output
   `~/cfrisk_data/sysms/ab/ms0NN.npz`). Restart (skips finished):
   `nohup setsid srun --jobid=19831 --overlap -N1 -n1 bash scripts/aux/sysms_gpu.sh > logs/sysms_gpu.log 2>&1 < /dev/null &`
   (any node with GPUs works: inputs and outputs are under home; use the rn05 job ids 19849 / 19891 from rn05.)
3. Gain head (A88): `scripts/sys_gain3.py`, four runs (GPU 0 taskfold; 1 behaviour; 2 H obs_noise; 3 wm disturbance), about
   14 min per split, expected done about 13:45. Each finished split is appended to `results/sys_gain3.jsonl` (field split),
   logs `logs/sys_gain3_{0..3}.log`. If interrupted, rerun only the axes whose splits are missing, e.g.
   `CUDA_VISIBLE_DEVICES=0 ~/envs/cfrisk-gbdt/bin/python -u scripts/sys_gain3.py wm disturbance`
   (a rerun appends again; de-duplicate by split when reading). Inputs are under home, so rn05 works.
Nothing of cfrisk is running on rn05. Nothing computes on rn00.

## Scheduled check-in
One-shot scheduled task "cfrisk ManiSkill population check", 14:11 CST, bound to the rn00 session (it stops existing at 16:13).
Its content: leave-one-engine-out both ways with the Meta-World (240) and ManiSkill (63) populations, update Table xeng and
Section 5.5 of paper/main.tex, record A86; then draft PROTOCOL_POP.md for a sealed series.

## Data
- Home `~/cfrisk_data` (quota 51.2G, 41.2G used): all derived dumps, queries, preds, ManiSkill assets, TeX toolchain
  (`tex/`), populations `sys1/` and `sysms/`. Manifest of rn00's local disk: `logs/rn00_files.tsv`.
- rn05 `/var/tmp/cfrisk/rn00_backup` (15G, until Jan 3): raw `data`, `data_an`, `wm` of the pilot (held-out seeds 55-59, four
  extra tasks, actuation noise). `wm` (110 checkpoints, 3.5G) was copied to `~/cfrisk_data/rn00/wm` on the user's instruction (12:25 CST, sizes and MD5 verified); `data` and `data_an` stay on rn05 only.
- rn05 `/var/tmp/cfrisk/cwm`: official CWM code (`repo`), venv (`venv`, torch 2.11 cu130), HF cache (`hf`: DINOv2-S, DINOv2-B,
  Ball-in-Cup policy). Use `. /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HOME=/var/tmp/cfrisk/cwm/hf MUJOCO_GL=egl`.
- rn04 `/var/tmp/cfrisk` (until Jan 1 06:08): pilot data, PPO checkpoints, TeX toolchain used by `paper/check.sh`
  (after rn00 is gone build on rn04, or restore `~/cfrisk_data/tex` to `/var/tmp/cfrisk` on rn05).

## Next steps (not started)
- After A88 finishes: record it in ASSUMPTIONS.md and the paper (first splits: selection on unseen tasks 0.306 -> 0.400).
- CWM alignment: generate HandReach / FetchReach / Ball-in-Cup data with the official code, train the DINOv2-S predictor,
  measure alpha*, beta* and TwinPrior on the latent model; then image-latent versions of 40-60 population systems.

## New world-model experiment: alignment with CWM (plan written 12:40 CST; start it from rn05, not from rn00)
Goal: test the two-coefficient picture and TwinPrior on the configuration used by the related papers: 224x224 images,
frozen pretrained encoder, attention predictor in feature space (official CWM code, MIT). The user approved the install
and downloads (2026-12-28) and said time is not pressing.

Environment (rn05 only, node-local, gone Jan 3 unless copied):
```
cd /var/tmp/cfrisk/cwm/repo && . ../venv/bin/activate
export CWM_OUTPUTS=/var/tmp/cfrisk/cwm/outputs HF_HOME=/var/tmp/cfrisk/cwm/hf MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy
```
Verified so far: venv imports (torch 2.11.0+cu130, CUDA available, mujoco 3.11.0); `pytest` ran (pass count not captured);
`reproduce.py results` prints the commands below; `collect.py hand --list` has 33 items (32 shards of 256 episodes + merge);
`predictors.py final --list` has 37 fits, including {hand,cup,fetch}_dinov2s_cls_h1_s{0,1,2}.
Not verified: wall time per stage on L40S, disk per dataset here (README: ~5 GB frames per factual collection, up to 70 GB
per evaluation population; frames can be deleted after encoding), the exact layout of population features beyond the
docstring "(parents x draws, 3 + actions, d)", and whether the readout stage needs extra arguments.

Step A, three environments x DINOv2-S (order matters; every command skips finished work; shards can run in parallel with
`--index I`, 32 CPUs per rn05 job):
```
for d in hand fetch cup; do
  python experiments/2_data/collect.py $d            # or: for i in $(seq 0 32); do ... --index $i & done
  python experiments/2_data/encode.py $d dinov2s_cls
  python experiments/2_data/population.py $d
  python experiments/2_data/encode.py $d dinov2s_cls --population
done
python experiments/3_train/readouts.py --help        # check usage first (not read yet)
python experiments/3_train/predictors.py final --list   # run only the indices of {hand,cup,fetch}_dinov2s_cls_h1_s*
python experiments/4_evaluate/score.py final --list     # same subset; gives the paper's counterfactual R2 (Tab. 5) to check against
```
Check: reproduce the paper's counterfactual R2 for these three (residual reuse 86-96% vs 38-46% for the model prediction on
four simulators, per the abstract) before measuring anything of ours.

Step B, our quantities on the CWM models (new script to write, e.g. scripts/cwm_ab.py, run with the CWM venv; read
cwm/evaluate.py and cwm/counterfactual.py for how predictions and the population are loaded):
- per dataset and seed, in feature space (standardised per coordinate by the factual increment) and in physical coordinates
  through the frozen readout: r = z_next - mu(z,a), c = mu(z,a') - mu(z,a), t = z_cf(a') - mu(z,a);
  best (alpha*, beta*), R2 of model prediction (0,1), residual reuse (1,1), best constants; permuted-surprise control.
- the question that decides the paper's story: is beta* far below 1 on a latent model too, and where does alpha* sit.
- then apply TwinPrior trained on the 240 Meta-World systems (zero-shot) and report R2; note that an ensemble is needed for two
  of its inputs (three seeds of the predictor can serve as the ensemble).
Step C, a small series inside CWM's benchmark: datasets hand_iid25/50/75, hand_affine50/100, hand_load, cup_iid50, fetch_iid50
are different "systems" of the same simulators (share of fresh disturbance, gain fault, load). Collect + encode + fit them
the same way (tags in experiments/configs/runs.yaml) and look at how alpha*, beta* move along these dials.
Step D, image-latent version of part of our population (40-60 systems): render Meta-World frames at 224x224 in
data/collect_sys.py (env `~/envs/cfrisk-mw`, MUJOCO_GL=egl), encode with DINOv2-S, fit CWM's predictor (cwm/predictor.py) per
system, export the same ab-format files as scripts/sys_ab.py, rerun scripts/sys_eval.py-style leave-series-out.
Not designed in detail yet; do it after A-C show what the coefficients look like.

Disk rules: home has about 6.5 GB left. Frames, features, fits and populations stay under /var/tmp/cfrisk/cwm/outputs on rn05
(527 GB free at 12:10); copy only small result files (JSON, per-query arrays of r, c, t in float16 if needed) to
~/cfrisk_data/cwm. Delete nothing that was not produced by this experiment.
Do not install anything else without asking the user (PassWater needs a separate Python 3.7 env: not approved, skip;
MAE-B and DINOv3-B were not downloaded).

### CWM stage A ownership (12:30 CST)
Both this rn00 session and the rn05 handover session launched stage A at 12:25; both stopped. Agreed division: the rn05
handover session owns ALL CWM runs (hand, fetch, cup; its script scripts/aux/cwm_stepA.sh). The rn00 session starts no
CWM process. Left behind by the rn00 runs (killed 12:27:11, nothing deleted): partial
outputs/data/{hand,fetch}/population/{frames.npy,resolved.json}, and outputs/data/{hand,fetch}/features/dinov2s_cls.pt
encoded from factual frames written while two collectors overlapped (12:25:34-12:26:07) -> verify against the re-collection
in outputs_check before trusting; re-encode if they differ. scripts/aux/cwm_stageA.sh is the rn00 session's script (unused now).

## Status at 13:40 CST (rn00 session)
Done since the first version: A88 gain head finished (21 splits; ASSUMPTIONS A88; paper Section 5.4, abstract, limitations
updated; builds, main text ends on p. 9). scripts/sys_xeng.py written (leave-one-engine-out, A86). PROTOCOL_POP_DRAFT.md written
(sealed series; thresholds need the user's agreement; not binding).
ManiSkill population: 29/63 systems collected and dumped (replay max diff 0.0 on all); second wave of 34 started ~13:25 and
needs ~2 h, so it ends close to the rn00 expiry (16:13). If it is cut off, restart on rn04 (both scripts skip finished systems):
```
nohup setsid srun --jobid=19831 --overlap -N1 -n1 bash -c "NP=30 bash ~/cfrisk/scripts/aux/sysms_collect.sh" > logs/sysms_collect.log 2>&1 < /dev/null & disown
nohup setsid srun --jobid=19831 --overlap -N1 -n1 bash -c "bash ~/cfrisk/scripts/aux/sysms_gpu.sh" > logs/sysms_gpu.log 2>&1 < /dev/null & disown
```
Then A86 (about 5 min on one GPU; appends results/sys_xeng.jsonl, prints medians):
```
srun --jobid=19831 --overlap -N1 -n1 bash -c "cd ~/cfrisk; CUDA_VISIBLE_DEVICES=0 ~/envs/cfrisk-gbdt/bin/python scripts/sys_xeng.py" | tee logs/sys_xeng_full.log
```
Early look with 29 systems (results/sys_xeng_early28.jsonl, not for the paper): Meta-World -> ManiSkill median R2 rr 0.515,
prior 0.574 (22/29), best constants 0.639; leave-one-task-out inside ManiSkill 0.630 (29/29); ManiSkill -> Meta-World 0.641 vs
rr 0.566 (198/240), but two global ManiSkill constants give 0.675. Then replace Table xeng / Section 5.5 of paper/main.tex
(still the old 30+12-system numbers) and record A86 in ASSUMPTIONS.md.

## Final status of the rn00 session, 15:20 CST (supersedes the 13:40 block where they differ)
Nothing started by the rn00 session is running any more on rn00, rn04 or rn05; nothing needs to be restarted.
Finished and pushed (last commit "A83/A86"):
- A88 gain head: all 21 splits; ASSUMPTIONS A88; paper Section 5.4 + Table gain.
- A83 ManiSkill population: all 63 systems collected and dumped (~/cfrisk_data/sysms, 1.1 GB; replay diff 0.0).
- A86 leave-one-engine-out (coefficients and gains): ASSUMPTIONS A83/A86; paper Section 5.5 + Table xeng, abstract,
  contributions and limitations updated. Paper builds, main text ends on p. 9, no undefined references.
- PROTOCOL_POP_DRAFT.md: sealed series, NOT binding; thresholds wait for the user's agreement.
Remaining, in this order:
1. CWM-aligned world model (owner: rn05 handover session; plan above and HANDOVER_CWM.md).
2. Sealed series: get the user's agreement on thresholds; write scripts/pop_score.py and rehearse on development systems;
   tag `pop-protocol-1`; generate S1 (Meta-World, rn05 CPUs, before Jan 3) and S2 (ManiSkill: experts are only on rn04
   /var/tmp/cfrisk/maniskill, gone Jan 1 06:08: collect S2 raw data before that or copy the experts); score once.
3. Paper: figures still show only the Meta-World population (a panel with the ManiSkill coefficients in fig_plane would
   help); applicability diagnosis / failure taxonomy; synthetic demonstration of Proposition 1; per-system distributions
   for the negative results (H=1 and H=8 for the gain head, ManiSkill -> Meta-World).
4. Paper build after rn00 is gone: paper/check.sh uses /var/tmp/cfrisk/texenv, present on rn04; on rn05 restore from
   ~/cfrisk_data/tex first.
Home quota: 46.9 of 51.2 GB used.

## 15:30 CST addendum: review of 2026-12-28
The user passed on a review (score 3, W1-W6). Plan, status and what was already changed: REVIEW_1228.md; experiment A90
(ASSUMPTIONS.md). Note: the "handover" session reported that it also runs on rn00, so CWM steps it launched via srun may
stop at 16:13 too; whoever continues must check `ps` on rn05 and restart scripts/aux/cwm_stepA.sh (skips finished work).

## ManiSkill experts are backed up (checked 15:35 CST)
rn04 /var/tmp/cfrisk/maniskill (299 MB, PPO checkpoints and assets) has an identical copy in ~/cfrisk_data/rn00/maniskill
(same file list; MD5 identical for every file except download .metadata/.lock stubs). To collect ManiSkill data on another
node: `MS_ASSET_DIR=~/cfrisk_data/rn00/maniskill` (envs/maniskill_env.py uses setdefault), or copy it to the node's /var/tmp.
So the sealed ManiSkill series does not depend on rn04 (the Jan 1 warning above no longer applies).

## rn05 session (started 2026-12-28 18:07 CST, after rn00 expired)
Runs on rn05 (shell in job 19891, 1 CPU; compute via `srun --jobid=19849 --overlap -N1 -n1 -c 32`). Checked at start: nothing of
cfrisk was running on rn05 (no python/srun steps, GPUs idle). TeX toolchain restored from ~/cfrisk_data/tex to rn05
/var/tmp/cfrisk/{texenv,texcache}; paper/check.sh works on rn05.
Order given by the user: W3 (ART baseline) -> W1 (six-row table) -> W2 (appendix proofs) -> W4 (task-clustered CIs in figures).
NOT to do: the sealed test of PROTOCOL_POP_DRAFT.md (thresholds not agreed; no tag, no sealed data).
- W3 done (A91, REVIEW_1228.md): ART at most level with residual reuse; main table tab:main replaces Table xeng.
- W1 done: six (alpha, beta) rows + 'alpha = 1, best beta' in tab:main; paragraph 'One coefficient or two' rewritten. Main text p. 9 (some 5.x sentences shortened; the harmful-alternative AUROC and cross-fit power ratio moved to Appendix B 'Gain level by split').
- W2 done: Appendix A proofs rewritten to match the main-text assumptions (details in REVIEW_1228.md); main text p. 9.
- W4 (intervals) done: task-clustered CIs in fig_lso, fig_fewshot, tab:main, gain text + Appendix B (REVIEW_1228.md). Sealed series not started (user: wait for thresholds).
State at the end of this round: all four items pushed; main text ends on p. 9; nothing of cfrisk is running on rn05.
Home quota ~46.9 of 51.2 GB used; this round added only small result/report files. Node-local data that are only on rn05 until Jan 3
are unchanged from HANDOVER_CWM.md (sysimg fits 11 GB, CWM outputs, rn00_backup data/data_an); nothing new was written there except
the TeX toolchain copy (/var/tmp/cfrisk/{texenv,texcache}, restorable from ~/cfrisk_data/tex).
- 2026-12-28 evening: A89 (CWM benchmarks + 48 image systems) written into the paper, failures included: main-text paragraph
  "Image world models" (5.5), Appendix C (Tables tab:cwm, tab:img), limitations, abstract, conclusion; A89 recorded in ASSUMPTIONS.md.
  Numbers copied from reports/cwm_alignment.md and reports/sysimg_tables.md, no rerun. Main text ends on p. 9 (pilot subsection and a
  few sentences shortened again; the hidden-disturbance remark is now only in Appendix B). P1-P7 of PROTOCOL_POP_DRAFT.md were listed
  to the user for a decision; still no tag, no sealed data.

## 2026-12-28 night (rn05 session): sealed series DONE (A92)
- User adopted the P1-P7 thresholds unchanged. PROTOCOL_POP.md is binding (tags pop-protocol-1, -1a: S2 seeds amended before any
  S2 data, -1b: beta-only and ART comparisons added before scoring at the user's request, no thresholds).
- Sealed data in home: ~/cfrisk_data/pop/{s1,s2}/{data,ab} (about 2.4 GB). Scored ONCE: results/pop_score.jsonl,
  reports/pop_sealed_score.txt. scripts/pop_score.py refuses a second run; do NOT delete the result and rerun.
- Result: P1-P7 all pass (S1 0.771 vs 0.592 rr, 114/120; new values 57/60; S2 25/28). Negative points reported in the paper:
  beta-only equals TwinPrior on Meta-World (0.772 vs 0.771), no new tasks in the series, gain head mean-gain ratio 1.38 on S2.
- Paper updated (abstract, Section 5.5 "Sealed test", limitations, Appendix C); main text ends on p. 9, no warnings.
- The old lines above saying the sealed test must not be run are superseded.
- GPUs: the user lent the GPUs of rn05 job 19849 to another project (2026-12-28); use rn04 (job 19831, ends Jan 1) for GPU work
  or ask. Home quota about 49.3 of 51.2 GB.

## 2026-12-29 (rn05 session): A93, CWM predictors on all 240 systems
User: MLP world models are "too toy"; rerun with CWM-type models. Done for state level and gain level (ASSUMPTIONS A93,
reports/sysimg_main_tables.md). Pipeline: scripts/aux/sysimg240_node.sh on rn04 (job 19831, ends Jan 1); dumps copied to rn05
/var/tmp/cfrisk/sysimg240 (gone Jan 3) and ab_physd/ab_phys to ~/cfrisk_data/cwm/sysimg240. Analysis: scripts/sysimg_main.py,
sysimg_main_report.py, sysimg_gain.py (run on a node that has /var/tmp/cfrisk/sysimg; set SYSIMG to another base if needed).
User decision 2026-12-29 ("cwm为主吧"): the CWM image population is now the MAIN experiment of paper/main.tex (Figs 1-3,
Tables 1-3, Sec. 5.1-5.4); all former MLP/state results moved verbatim to Appendix B (app:mlp), Sec. 5.5 summarises them and the
sealed test (state models only). Main text 9 pages, no warnings. Figures: scripts/paper_figs_cwm.py (old ones kept as
paper/figures/fig_*_mlp.pdf); per-system coefficients: scripts/sysimg_coef.py -> results/sysimg_coef_{physd,feat}.json.
Open: no sealed test exists for image world models; fig_lso_cwm y-label still reads "state R2".
rn05 GPUs of job 19849 are lent to another project; rn03 job 19943 not used (ownership unclear). Home quota 49.8 / 51.2 GB.

2026-12-29: full copy of the image-population data (features, CWM checkpoints, all dumps, state models; 56 GB, 1926 files,
size and file count equal to the rn05 copy) is on rn03 at /scratch/hmn2q_cfrisk/sysimg240 (persistent scratch disk, not /var/tmp,
which is full with another account's data). User allowed use of rn03 job 19943 (4 GPUs, to ~Jan 5). For the analysis scripts set
SYSIMG=/scratch/hmn2q_cfrisk/sysimg240.

2026-12-30 (A94-A96, see reports/A96_image_population_340_report.md): image population extended to 340 systems (img0240-0339 with
H = 16, 32); TwinPrior for images now uses six system-level medians (SYSCTX=1); paper rewritten for 340 systems (9 pages).
Main numbers: reuse 0.507, constants 0.553, TwinPrior 0.596 (330/340 above reuse, 307 above constants), best 0.607.
All data for the 340 systems: rn03 /scratch/hmn2q_cfrisk/sysimg240 (use as SYSIMG). CWM venv on rn03: /var/tmp/cfrisk/cwm is a
symlink to /scratch/hmn2q_cfrisk/cwm. User released all 12 GPUs and wants iteration to continue without stopping (target >= 5).
DONE 2026-12-30: sealed image series scored once, I1-I6 all pass (PROTOCOL_IMG.md Outcome, results/img_score.jsonl - never rerun or delete; report reports/A99_sealed_image_series_report.md). Sealed dumps: rn03 /scratch/hmn2q_cfrisk/s3.
scripts/img_score.py (rehearse on dev), tag, generate 120 systems (data/make_systems_img_s3.py to be written), score once.

2026-12-30 late: A100 headroom diagnostic and A101 ManiSkill image population done (reports/A101_second_engine_and_headroom_report.md).
Cross-engine with image models: prior 0.390 vs reuse 0.213 on 84/84. Data: rn05 /var/tmp/cfrisk/msimg, rn03 /scratch/hmn2q_cfrisk/msimg.
Nothing running. Open ideas: gain head on ManiSkill image systems; state models on the ManiSkill image episodes; sealed criteria for a second ManiSkill draw.

2026-12-31: A102 (DINOv2-B encoder, 60 new systems, paired with DINOv2-S) and A103 (other predictor recipes) done; summary figure
paper/figures/fig_transfer_cwm.pdf (scripts/paper_fig_transfer.py) is Figure 3 of the main text; the few-shot figure moved to
Appendix F; conclusion folded into "Limitations and conclusion". rn04 has expired. Dumps: rn05 /var/tmp/cfrisk/{encb,encb_dinov2s_cls,
msimg,s3,sysimg340,sysimg_hist} (gone Jan 3), rn03 /scratch/hmn2q_cfrisk/{sysimg240,s3,msimg,encb,encb_dinov2s_cls}.
Open: other encoder families (MAE / SigLIP / CLIP specs exist in the CWM repo; weights need a download = needs the user's approval).
2026-12-31: A104 (MAE and SigLIP 2 encoders, 60 new systems, DINOv2-S on the same episodes) done: above reuse 55/60, 58/60, 57/60; paper Appendix F 'Encoders of other families', Figure 3 row pooled (169/180). rn04 (job 19831) ends 2027-01-01 06:08; nothing of ours is only there.
2026-12-31: A105 outside review 3/6; gain head without transport inputs is level with the full head (negative for the coefficients; in the paper); model-strength grouping added. Open text items listed in ASSUMPTIONS A105 (3).
2026-12-31: A106 four-times-data pairs done (model prediction on twin queries unchanged; prior 38/40 and 39/40 above reuse). rn04 job 19831 ends Jan 1 06:08; all its results are merged to rn05.
2027-01-01: A107 text pass (Table 5 normalisation unified; Appendices B and G wording). rn04 job 19831 was cancelled at 03:39; features/checkpoints that were only on rn04 are gone, all dumps are on rn05 (+ rn03).
2027-01-01: A108 log-only baselines on 296 image systems (calibration slope 0.518, persistence 0.115; prior 0.596) in Table 2 and Appendix F.
2027-01-01: A109 coverage check (abstain to residual reuse outside the source range of six system-level medians): fires on the three clean benchmarks, not on gain-fault variants, 10/340 dev, 0/84 ManiSkill. Post hoc; optional; in paper.
2027-01-01: A110 second outside review 3/6; system-level-only prior equals the full prior on images (0.597 vs 0.599); K curve; limitations now state that alpha*<1 is mostly model/readout error (disturbances are shared by design).
