# cf_risk: Day 1 report (2026-12-15, rn03)

**In short:** the pilot reproduces, and G1 passes on all three criteria. But with an MLP world model, act_dist is no longer the strongest baseline: the hand-built `rankavg` is. MetaCFR beats it only narrowly. Robot work is waiting on install approval.

## What ran
| Step | Runs | Wall time | Output |
|---|---|---|---|
| 1 AUDIT | — | — | AUDIT.md, INSTALL_REQUEST.md |
| 2 Pilot reproduction (RFF, seeds 0–2) | 36 | 45 s (4×8 threads) | results/day1_synth.jsonl, day1_synth_summary.md |
| 3 Dump + MetaCFR (RFF, p=2, seeds 0–4) | 50 | 62 s | results/day1_dump.jsonl, meta_np.jsonl, /var/tmp/cfrisk/dump_np |
| 4 Mechanism `contact` (probe, seed 0) | 6 | ~20 s | results/contact_probe.jsonl |
| 5 torch port (schedule probe, seed 0) | 11 | ~6 min | results/torch_steps.jsonl |
| G1 (torch, 6 mech × 2 policies × seeds 0–4, dumps) | 60 | 9.5 min on 4 GPUs (140 s/run, 16 at a time) | results/g1_torch.jsonl, meta_g1_v1/v2.jsonl, gates.jsonl |

Every jsonl line carries `git: null`, script_sha256, gpu_name and host. Only dev seeds were used.

## Pilot reproduction (RFF), against HANDOFF §0
| | ours | pilot |
|---|---|---|
| act_dist mean AUROC (top-20% query risk) | 0.860 | 0.86 |
| ens_contrast / rankavg / ilo_coord | 0.801 / 0.790 / 0.698 | 0.80 / 0.79 / 0.70 |
| act_dist best | 99/120 cells | 104/120 |
| MetaCFR − act_dist (lam0, lam0.5, lam1, wall, rot) | +0.016, −0.001, −0.018, +0.025, +0.043 | +0.017, 0.000, −0.017, +0.024, +0.044 |
| conformal cov_abs support / flip (min) | 0.995 / 0.821 | ≥ 0.995 / 0.82 |
| rot ilo_true vs interaction ratio | 0.474–0.538 | 0.47–0.53 |

Switching: the hand-built switch's error relative to the better fixed choice is +3% (support), +9% (uniform), +24% (local) and −3% (flip). Perfect switching would gain 19–27%; the pilot said 10–15%. I can't see the pilot's jsonl, so the aggregation is probably different; the conclusion is the same (ASSUMPTIONS A5).

## Strong contact (step 4)
With `contact` = wall + bounce + reversed tangential push in contact (contact = 2.0), share_interaction is 0.34–0.58 with RFF and 0.40 with MLP. That meets the ≥ 0.3 target. Pure stick (contact = 1.0) gave only 0.13–0.34 (ASSUMPTIONS M1).

## Gate G1 (torch backend): PASS
| criterion | threshold | result |
|---|---|---|
| (a) MetaCFR − act_dist, mean over held-out mechanisms | ≥ +0.02, higher on ≥ 3 | **+0.122**, higher on 6/6 → PASS |
| (b) cov_abs on support, every cell | ≥ 0.89 | min **0.994** (60 cells) → PASS |
| (c) rot: ilo_true vs top-20% interaction ratio | in [0.45, 0.55] | per policy × family means 0.498–0.525; every run 0.474–0.541 → PASS |

## The real comparison (torch, leave-one-mechanism-out, AUROC top-20% query risk)
| held out | MetaCFR | rankavg | best single (FEATS) | act_dist | MetaCFR − rankavg | nAURC MetaCFR / rankavg |
|---|---|---|---|---|---|---|
| contact | 0.925 | 0.895 | ens_contrast 0.874 | 0.786 | +0.030 | 0.167 / 0.227 |
| lam0 | 0.924 | 0.913 | ens_contrast 0.897 | 0.757 | +0.011 | 0.091 / 0.108 |
| lam0.5 | 0.916 | 0.908 | contrast_norm 0.902 | 0.842 | +0.008 | 0.141 / 0.162 |
| lam1 | 0.901 | 0.898 | contrast_norm 0.911 | 0.891 | +0.003 | 0.169 / 0.209 |
| rot | 0.940 | 0.921 | ens_contrast 0.914 | 0.787 | +0.019 | 0.093 / 0.125 |
| wall | 0.914 | 0.903 | ens_contrast 0.894 | 0.721 | +0.011 | 0.108 / 0.130 |
| **mean** | **0.920** | 0.906 | | 0.798 | **+0.014** | |

**Finding F1.** Which single score is best depends on the world model.
- With RFF, act_dist is best in 163/200 cells.
- With an MLP, act_dist is best in only 16/240 cells. rankavg is best in 144, contrast_norm in 55.

The MLP's error is larger and varies with the state, so it dominates the risk. MetaCFR is at or near the top on both backends, and it has the lowest nAURC in every held-out mechanism on both. That makes it more robust than any fixed score. But its margin over rankavg (+0.014) is below the +0.03 that G3 will ask for on robots. G3 compares against single scores only and doesn't list rankavg, but I will report rankavg next to it.

## Switching and conformal (torch)
- Hand-built switch vs the better fixed choice: contact −1%, lam0 +7%, lam0.5 0%, lam1 −7%, rot +2%, wall +13%. Perfect switching: −5% to −31%. So the switch is still not reliably useful.
- cov_abs minimum / mean by family: support 0.994 / 0.999, local 0.999 / 1.0, uniform 0.906 / 0.984, **flip 0.672 / 0.92**. Off-support coverage breaks down, as expected.
- Tightness (U²/err, median): support 18×, flip 3×.

## Method changes (ASSUMPTIONS.md)
- M1: new mechanism `contact`.
- M2: torch backend (20k steps, batch 256, lr 3e-3, cosine).
- M3: meta_lomo now also reports rankavg.

No gate threshold was touched; the G1 checker (scripts/g1_check.py) was written and hashed before the results were in. Pristine code is in code/orig/.

## Installs
None yet. The request is in INSTALL_REQUEST.md: a venv at ~/envs/cfrisk-sim with robosuite 1.5.1, mujoco 3.3.0, mani_skill 3.0.1 and h5py, plus the RoboMimic v1.5 low-dim hdf5 files and ManiSkill PPO checkpoints into /var/tmp/cfrisk.

## Open questions for huan
1. Approve the install list above. This blocks Days 2–7.
2. Git identity for ~/cfrisk. Until then, nothing is committed and git is null.
3. Share the robot env wrappers with cfnoise (DESIGN 15.1)?
4. Renew Slurm job 19707 before 2026-12-22 11:53.
5. (New) Should rankavg be a must-beat baseline in G3 alongside the single scores? Adding it now, before any robot result, would not be adjusting a threshold after the fact. Only huan can decide.

## Plan for tomorrow
- With install approval: build the env wrappers with full-state save and restore. For robosuite this includes the controller state; the rn05 log shows `set_state` alone leaves replay errors of 0.46–1.5. Then the replay test for G2, per-task sim speed, and data regeneration under /var/tmp/cfrisk/data.
- Without approval: build the repo layout from HANDOFF §3 (twinworld, features, detect, eval, truth, plus the test that features/ and detect/ never import truth/), move the synth code into it, and check that it gives the same numbers.
