"""A93: gain level and decisions (scripts/sys_gain3.py, unchanged logic) on the image population with CWM predictors.
VER=physd (default; outcomes through the readout), phys (twin outcome = simulator state) or state (MLP ensemble, same data).
Splits: behaviour, disturbance, H (leave one value out) and five task folds. -> results/sysimg_gain.jsonl (field version).
usage: VER=physd python scripts/sysimg_gain.py [axes...]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg"); VER = os.environ.get("VER", "physd")
base, ab = {"physd": (S, "ab_physd"), "phys": (S, "ab_phys"), "state": (S + "/state", "ab")}[VER]
g = open(os.path.join(HERE, "sys_gain.py")).read(); g = g[:g.index("def evals(sid, M):")]; n0 = g
g = g.replace('os.path.expanduser("~/cfrisk_data/sys1")', repr(base)).replace('"data/systems_stage1.json"', '"data/systems_img.json"').replace('f"{B}/ab/*.npz"', 'f"{B}/%s/*.npz"' % ab); assert g != n0
g += '\nfor _v in ALL.values():\n    for _f in FAMS: _v["fam"][_f]["X"] = np.nan_to_num(np.asarray(_v["fam"][_f]["X"], dtype=np.float32), neginf=-30.0, posinf=30.0)\n'
h = open(os.path.join(HERE, "sys_gain3.py")).read(); a = h.index("src_ = open("); b = h.index("\n", a); h = h[:a] + h[b:]; n1 = h
h = h.replace('["behaviour", "disturbance", "H", "wm", "obs_noise"]', '["behaviour", "disturbance", "H"]').replace('"results/sys_gain3.jsonl"', '"results/sysimg_gain.jsonl"').replace('dict(exp="sys_gain3", split=', f'dict(exp="sysimg_gain", version="{VER}", n_sys=len(ids), split='); assert h.count("sysimg_gain") == 2 and '"wm"' not in h
exec(g + h, {"__file__": os.path.join(HERE, "sys_gain3.py"), "__name__": "__main__"})
