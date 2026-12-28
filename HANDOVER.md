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
