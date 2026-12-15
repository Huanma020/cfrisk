# AUDIT — kc-sse-ml-rn03 (written 2026-12-15T12:38:42-06:00)

## Hardware / job
```
index, name, memory.total [MiB], driver_version
0, NVIDIA RTX A6000, 49140 MiB, 580.159.04
1, NVIDIA RTX A6000, 49140 MiB, 580.159.04
2, NVIDIA RTX A6000, 49140 MiB, 580.159.04
3, NVIDIA RTX A6000, 49140 MiB, 580.159.04
| NVIDIA-SMI 580.159.04             Driver Version: 580.159.04     CUDA Version: 13.0     |
CPU(s):              128
Model name:          AMD EPYC 7H12 64-Core Processor
Slurm job 19707: cpus=32, gpus=4, partition=research, ends 2026-12-22T11:53:16
              total        used        free      shared  buff/cache   available
Mem:            503          58         179           1         266         440
 Filesystem            Size  Used Avail Use% Mounted on
 /dev/sda4             777G   18G  719G   3% /
 /dev/md127            3.5T  3.3T   38G  99% /scratch
 192.168.100.10:/home  7.0T  4.6T  2.4T  66% /home
                 16507M  51200M  51200M            139k       0       0        
VERSION="8.10 (Green Obsidian)"
4.18.0-553.126.1.el8_10.x86_64
```

## qcpu env
```
3.11.18 torch 2.8.0+cu128 cuda 12.8 gpus 4 numpy 2.4.6 scipy 1.17.1 pandas 3.1.2 mpl 3.11.2
```

## Simulator presence (expected to fail)
```
robosuite    ModuleNotFoundError: No module named 'robosuite'
robomimic    ModuleNotFoundError: No module named 'robomimic'
mani_skill   ModuleNotFoundError: No module named 'mani_skill'
mujoco       ModuleNotFoundError: No module named 'mujoco'
sapien       ModuleNotFoundError: No module named 'sapien'
gymnasium    ModuleNotFoundError: No module named 'gymnasium'
h5py         ModuleNotFoundError: No module named 'h5py'
sklearn      ModuleNotFoundError: No module named 'sklearn'
```

## Network (checked 2026-12-15)
PyPI and files.pythonhosted.org, download.pytorch.org (cu128), GitHub (web, API, git), Hugging Face (incl. the xet CDN for large files), and conda-forge all work. `cdn-lfs.huggingface.co` does not resolve, but HF no longer uses it.

## Prior knowledge relevant to the robot gates (from ~/wav_research/RESEARCH_LOG.md, read-only)
- The working combination on rn05 was python 3.10, numpy<2, robosuite 1.5.1, mujoco **3.3.0** (3.17 broke robosuite 1.5.1), mani_skill 3.0.1, h5py, and robomimic 0.3.0 installed with --no-deps (not used). RoboMimic v1.5 datasets need robosuite 1.5.x.
- **robosuite controllers keep internal state that `set_state` does not restore.** Replaying a logged chunk from the restored MuJoCo state gave a normalised squared error of 1.5 (Square) / 0.46 (Lift). Replaying t−1 first brought it down to 0.51 / 0.30, but not to zero (solver warm-start). ManiSkill replays are history-free (mismatch 0.0002–0.003). → For G2's < 1e-5 replay criterion, `envs/robomimic_env.py` must snapshot the controller state too (deepcopy of the controller objects, or the full env), not only the MuJoCo qpos/qvel. Even ManiSkill's 2e-4 is above 1e-5. This is a known risk for G2.
- rn05's /var/tmp/wav_research is node-local and not visible from rn03; nothing was copied.

## Installs (approved by huan 2026-12-15, done 13:15)
- venv `~/envs/cfrisk-sim` (1.8 GB), created with `qcpu/bin/python -m venv --system-site-packages`, so it reuses qcpu's torch 2.8.0+cu128 and numpy 2.4.6. qcpu's site-packages list is unchanged (checked before and after).
- `pip install robosuite==1.5.1 mujoco==3.3.0 mani_skill==3.0.1 h5py`. This resolved to robosuite 1.5.1, mujoco 3.3.0, mani_skill 3.0.1, sapien 3.0.3, h5py 3.16.0, gymnasium 1.4.0, numba 0.68.1, mink 0.0.13, mplib 0.1.1, pytorch_kinematics 0.7.6, opencv-python 5.1.0.95, trimesh 5.2.5, plus small dependencies (full list in pip output). numpy was not changed.
- Data:
  - `/var/tmp/cfrisk/robomimic/{lift,can,square}/{ph,mh}/low_dim_v15.hdf5`, from HF `robomimic/robomimic_datasets` v1.5. Sizes match HF; 200 ph / 300 mh demos each.
  - `/var/tmp/cfrisk/maniskill/demos/{PullCube,PokeCube,LiftPegUpright}-v1/rl/`, via `mani_skill.utils.download_demo` (108 MB, includes `ppo_pd_ee_delta_pose_ckpt.pt`).
- Smoke test (`scripts/smoke_sims.py`, 1 thread, ms per env step): Can 21, Square 11, PullCube 3.8, PokeCube 6.0, LiftPeg 5.0. Lift measured 176 ms, which is probably first-call JIT; to re-measure.
- Harmless warnings: SAPIEN finds no Vulkan ICD (we don't render); robosuite_models is not installed (only needed for other robots).
