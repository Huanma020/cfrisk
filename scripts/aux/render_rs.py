import os, sys; os.environ["MUJOCO_GL"] = "egl"
from PIL import Image
import robosuite as suite
key, name = sys.argv[1], sys.argv[2]
env = suite.make(name, robots="Panda", has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True, camera_names="agentview", camera_heights=384, camera_widths=384)
o = env.reset(); Image.fromarray(o["agentview_image"][::-1]).save(f"paper/figures/thumbs/{key}.png"); print(name, "ok", flush=True); os._exit(0)
