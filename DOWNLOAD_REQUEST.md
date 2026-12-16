# Download request (plan item 1: more TRAINING tasks for MetaCFR) — awaiting huan's yes. Nothing downloaded.

Why: cross-task transfer is the bottleneck (M8: in-task training +0.041/6-of-6 vs cross-task +0.019/1-of-6), and more
training data per task already helped (seed-0-only 0/6 -> seeds 0–2 2/6). Extra tasks would be used ONLY as training
tasks for MetaCFR; the 6 evaluation tasks and the G3 definition stay unchanged.
No package installs; the existing venv ~/envs/cfrisk-sim already has mani_skill 3.0.1 and robosuite 1.5.1.

Exact list (all to node-local /var/tmp/cfrisk/, sizes from HF metadata):
| asset | source | size |
|---|---|---|
| PickCube-v1 RL demos + PPO ckpts (pd_ee_delta_pose used) | HF dataset haosulab/ManiSkill_Demonstrations, demos/PickCube-v1/rl/ (via mani_skill download_demo) | 63.2 MB |
| PushCube-v1 RL demos + PPO ckpts | same, demos/PushCube-v1/rl/ | 40.5 MB |
| StackCube-v1 RL demos + PPO ckpts | same, demos/StackCube-v1/rl/ | 53.7 MB |
| RollBall-v1 RL demos + PPO ckpts | same, demos/RollBall-v1/rl/ | 42.5 MB |
| RoboMimic tool_hang ph low_dim_v15.hdf5 | HF dataset robomimic/robomimic_datasets, v1.5/tool_hang/ph/ | 198.6 MB |
Total ~400 MB. (PushT-v1 101.5 MB and RoboMimic transport are left out: PushT is not pd_ee_delta_pose 7-D; transport is two-arm 14-D.)

Compute after approval: per new task × seeds 0–9, collection (ManiSkill ~16 min/seed on 32 CPU procs), queries
(~20 min/seed), WM + eval (~3 min/seed/GPU) — roughly 10 h for 5 tasks × 10 seeds, running in the background.
