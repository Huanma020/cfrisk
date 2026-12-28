# Handover: CWM-aligned world-model experiment (A89). Written 2026-12-28 13:00 CST by the session "MetaCFR-S 项目交接"

That session runs on rn00 (job 19816) and ends with it at 16:13 CST, like the one that wrote HANDOVER.md. Everything it
launched on rn05 goes through srun clients on rn00, so every step still running at 16:13 stops then. Nothing needs to be
cancelled or deleted. All commands below skip finished work; run them FROM rn05 (session "kc-sse-ml-rn05-happy-book" or any
shell on rn05), with `--jobid=19849` or `--jobid=19891` (both rn05, until Jan 3).

## Layout (rn05 node-local, gone Jan 3)
- `/var/tmp/cfrisk/cwm/{repo,venv,hf}`: official CWM code and environment. `outputs/`: data, features, readouts, fits, scores.
  `quarantine_1228/`: hand and fetch factual data written while two pipelines overlapped at 12:25 (176 and 236 black frames);
  not used, replaced by a clean re-collection (rollouts identical, verified).
- `/var/tmp/cfrisk/sysimg/`: image population (step D): `data/<id>/meta.npz`, `feat/<id>.pt`, `fits/<id>/`, `ab_feat/`, `ab_phys/`,
  `state/ab/` (state world model on the same systems).
- Population frames are removed after encoding by `scripts/aux/cwm_disk.sh` (17-69 GB each; the disk went from 503 GB to
  150 GB free in 20 min). Raw frames of image systems are removed by `scripts/sysimg_encode.py` after encoding.
- A copy of `venv` and `repo` is on rn00 `/var/tmp/cfrisk/cwm` (used by `scripts/aux/cwm_rn00_worker.sh` until 16:13).

## Restart commands (from ~/cfrisk on rn05; each is idempotent)
```
J="nohup setsid srun --jobid=19849 --overlap -N1 -n1 -c 32"
# step A/C data: factual collection, encoding, populations, readouts (per dataset; restarts an interrupted population from zero)
for x in "hand 0" "fetch 1" "cup 2" "hand_iid25 3" "hand_iid50 0" "hand_iid75 1" "hand_affine50 2" "hand_affine100 3" "hand_load 0" "fetch_iid50 1" "cup_iid50 2"; do
  $J bash scripts/aux/cwm_stepC.sh $x >> logs/cwm/restart_data.log 2>&1 < /dev/null & done     # its own fit step is wrong for *_iid* (see below); harmless
$J bash scripts/aux/cwm_disk.sh > logs/cwm/disk.log 2>&1 < /dev/null &                          # frees population frames once encoded
# predictors: three DINOv2-S seeds of every dataset (official predictor.fit, final recipe)
$J bash scripts/aux/cwm_fits.sh "0 1 2" "0 1 2 3" hand fetch cup hand_iid25 hand_iid50 hand_iid75 hand_affine50 hand_affine100 hand_load fetch_iid50 cup_iid50 > logs/cwm/fits_restart.log 2>&1 < /dev/null &
# measurement (needs population features, state readout, three fits):  results/cwm_ab.jsonl, outputs/ab/<dataset>_dinov2s_cls.npz
bash scripts/aux/cwm_measure.sh hand fetch cup ...
# step D (48 image systems): render + encode, CWM predictor + dump, state model, evaluation
$J bash scripts/aux/cwm_stepD_data.sh 1 > logs/sysimg/stepD_data.log 2>&1 < /dev/null &
rm -rf logs/sysimg/claim        # claims of workers that died; only when no sysimg_ab.py is running anywhere
$J bash scripts/aux/cwm_stepD_fit.sh "0 1 2 3" > logs/sysimg/stepD_fit.log 2>&1 < /dev/null &
$J bash scripts/aux/cwm_stepD_state.sh "0 1" > logs/sysimg/stepD_state.log 2>&1 < /dev/null &
```
## Known problems
- `predictors.py TAG --list` (and `score.py --list`) print one log line before the items, so indices taken from the list with
  `grep -n` are one too high. `cwm_stepA.sh` / `cwm_stepC.sh` did this: they fitted seeds 1 and 2 (and history 2 for `*_iid50`,
  killed) and their `score` step fails. `scripts/cwm_fit.py DATASET SEED` addresses fits by name; use it.
  The indices in HANDOVER.md ("hand 4 5 6, cup 10 11 12, fetch 16 17 18") have the same shift: the right 0-based ones are 3-5, 9-11, 15-17.
- hand_iid25 / hand_iid75 have no DINOv2-S entry in runs.yaml; `cwm_fit.py` fits them with the same recipe.
- Meta-World resets are not reproducible across processes (object positions differ for the same seed), so the image systems
  are new realisations of the 48 specs, not the episodes of the state systems `sys....`. Twin branches are exact (replay 0.0).
