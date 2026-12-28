"""Task thumbnails for the overview figure (simulator renders of an initial state after a few random steps)."""
import sys, os, numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
from PIL import Image
import gymnasium as gym, mani_skill.envs
for key, name in [("pickcube", "PickCube-v1"), ("pushcube", "PushCube-v1"), ("stackcube", "StackCube-v1"), ("pullcube", "PullCube-v1"), ("pokecube", "PokeCube-v1"), ("liftpeg", "LiftPegUpright-v1"), ("rollball", "RollBall-v1")]:
    try:
        env = gym.make(name, obs_mode="state", control_mode="pd_ee_delta_pose", render_mode="rgb_array"); env.reset(seed=0)
        for _ in range(6): env.step(env.action_space.sample() * 0.2)
        im = env.render(); im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im); im = im[0] if im.ndim == 4 else im
        Image.fromarray(im.astype(np.uint8)).save(f"{out}/{key}.png"); print(name, im.shape, flush=True); env.close()
    except Exception as e: print(name, "FAIL", repr(e)[:300], flush=True)
try:
    os.environ.setdefault("MUJOCO_GL", "egl"); import robosuite as suite
    for key, name in [("lift", "Lift"), ("can", "PickPlaceCan"), ("square", "NutAssemblySquare"), ("tool_hang", "ToolHang")]:
        try:
            env = suite.make(name, robots="Panda", has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True, camera_names="agentview", camera_heights=384, camera_widths=384)
            o = env.reset(); Image.fromarray(o["agentview_image"][::-1]).save(f"{out}/{key}.png"); print(name, "ok", flush=True); env.close()
        except Exception as e: print(name, "FAIL", repr(e)[:300], flush=True)
except Exception as e: print("robosuite FAIL", repr(e)[:300])
