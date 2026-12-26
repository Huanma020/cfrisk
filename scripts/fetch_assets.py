"""Re-download the approved assets (same as on rn03, ASSUMPTIONS M1/M9) to node-local /var/tmp/cfrisk. Idempotent."""
import os, shutil, sys
from huggingface_hub import hf_hub_download, snapshot_download
R = "/var/tmp/cfrisk"
for t in ["lift", "can", "square", "tool_hang"]:
    for q in (["ph"] if t == "tool_hang" else ["ph", "mh"]):
        dst = f"{R}/robomimic/{t}/{q}/low_dim_v15.hdf5"
        if os.path.exists(dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        p = hf_hub_download("robomimic/robomimic_datasets", f"v1.5/{t}/{q}/low_dim_v15.hdf5", repo_type="dataset")
        shutil.copy(p, dst); print("ok", dst, os.path.getsize(dst) >> 20, "MB", flush=True)
for env in ["PullCube-v1", "PokeCube-v1", "LiftPegUpright-v1", "PickCube-v1", "PushCube-v1", "StackCube-v1", "RollBall-v1"]:
    d = f"{R}/maniskill/demos/{env}/rl"
    if os.path.exists(f"{d}/ppo_pd_ee_delta_pose_ckpt.pt"): continue
    snapshot_download("haosulab/ManiSkill_Demonstrations", repo_type="dataset", allow_patterns=[f"demos/{env}/rl/*"],
                      local_dir=f"{R}/maniskill")
    print("ok", d, sorted(os.listdir(d)), flush=True)
