# Install request for huan (nothing installed yet)

**Where:** a new venv at `~/envs/cfrisk-sim`, built from qcpu's Python 3.11 with `--system-site-packages`. It reuses qcpu's torch 2.8.0+cu128 without changing qcpu. It lives in home, so it survives a move to another node. Estimated size about 1.5 GB (home has 33.5 GB free).
If pip needs a different numpy, the change applies inside the venv only. qcpu keeps numpy 2.4.6.

**pip packages (pinned to the combination that worked on rn05):**
| package | version | why |
|---|---|---|
| robosuite | 1.5.1 | Lift / Can / Square (RoboMimic v1.5 datasets need 1.5.x) |
| mujoco | 3.3.0 | 3.17+ breaks robosuite 1.5.1 (rn05 log) |
| mani_skill | 3.0.1 | PokeCube / PullCube / LiftPegUpright |
| h5py | latest (3.16.0) | reads the RoboMimic hdf5 files |

These pull in their own dependencies: numba, mink, opencv-python, pynput, termcolor, pytest, tqdm, Pillow, sapien 3.0.x, gymnasium, mplib==0.1.1, pytorch_kinematics==0.7.6, trimesh, transforms3d, dacite, tyro, GitPython, huggingface_hub, imageio[ffmpeg], IPython, nvidia-ml-py, and others.
Not installing the `robomimic` package: PyPI only has 0.3.0, which is not used. We only need its hdf5 files.

**Data downloads (all to the node-local `/var/tmp/cfrisk/`):**
- RoboMimic v1.5 `low_dim_v15.hdf5` for lift, can and square × {ph, mh}: 6 files, from the robomimic HF dataset repo.
- ManiSkill3 RL demos + PPO checkpoints for PullCube-v1, PokeCube-v1 and LiftPegUpright-v1 via `python -m mani_skill.utils.download_demo` (~108 MB per the rn05 log).

**Not changed:** drivers, CUDA, qcpu, cfnoise.
