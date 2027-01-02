"""A118: development base in physical increments for all systems with dumps.  Links the 296 systems of
/var/tmp/cfrisk/sysimg340_clean_inc/{ab_inc,ab_physd} and adds the refitted systems found under the bases given as arguments
(each with ab_phys, ab_physd, rho0, data): ab_inc is built as in scripts/sysimg_clean_inc.py (true changes of the simulator state
against the read-out predicted change).  usage: python scripts/devinc_build.py OUT BASE [BASE ...]"""
import os, sys, numpy as np
OUT = sys.argv[1]; OLD = "/var/tmp/cfrisk/sysimg340_clean_inc"; FAMS = ("support", "local", "uniform", "flip"); n = [0, 0]; left = []
for v in ("ab_inc", "ab_physd"):
    os.makedirs(f"{OUT}/{v}", exist_ok=True)
    for f in os.listdir(f"{OLD}/{v}"):
        if not os.path.lexists(f"{OUT}/{v}/{f}"): os.symlink(os.path.realpath(f"{OLD}/{v}/{f}"), f"{OUT}/{v}/{f}")
n[0] = len(os.listdir(f"{OUT}/ab_inc"))
for B in sys.argv[2:]:
    for f in sorted(os.listdir(f"{B}/ab_phys")):
        sid = f[:-4]
        if os.path.lexists(f"{OUT}/ab_inc/{f}"): continue
        if not os.path.exists(f"{B}/rho0/{sid}.npy"): left.append((sid, "no rho0")); continue
        z = dict(np.load(f"{B}/ab_phys/{f}")); D = np.load(f"{B}/data/{sid}/meta.npz"); act = (D["nxt"] - D["obs"])[~D["is_test"]].std(0) > 1e-6; s1 = D["nxt"][D["ev"]][:, act]; sd = z["sd_d"]; rho0 = np.load(f"{B}/rho0/{sid}.npy") / sd
        if not all(np.isfinite(z[k].astype(np.float64)).all() for k in ["r"] + [f"t_{q}" for q in FAMS]): left.append((sid, "float16 overflow")); continue
        z["r"] = (z["r"].astype(np.float64) - (z["y"] - s1) / sd + rho0).astype(np.float32); z["y"] = s1.astype(z["y"].dtype)
        for q in FAMS: z[f"t_{q}"] = (z[f"t_{q}"].astype(np.float64) + rho0).astype(np.float32)
        np.savez(f"{OUT}/ab_inc/{f}", **z); os.symlink(os.path.realpath(f"{B}/ab_physd/{f}"), f"{OUT}/ab_physd/{f}"); n[1] += 1
print("old", n[0], "added", n[1], "left out", left, "total", len(os.listdir(f"{OUT}/ab_inc")))
