"""A89 step D: DINOv2-S features of one image system (CWM venv, rn05). Reads $CFRISK_SYSIMG/<id>/{frames.npy, cf_*.npy},
writes /var/tmp/cfrisk/sysimg/feat/<id>.pt (z (episodes, T+1, d), cf_<family> (events, d); float16) and <id>_sample.npz
(a few frames for figures), then removes the frames it encoded (8.5 GB per system; produced by data/collect_sysimg.py)."""
import fcntl, os, sys, numpy as np, torch
from cwm import encoders
B = os.environ.get("CFRISK_SYSIMG", "/var/tmp/cfrisk/sysimg/data"); F = os.path.join(os.path.dirname(B), "feat"); os.makedirs(F, exist_ok=True); FAMS = ("support", "local", "uniform", "flip"); enc = None; ENC = os.environ.get("ENC", "dinov2s_cls")      # A102: other frozen encoders of the CWM release
for sid in sys.argv[1:]:
    d = f"{B}/{sid}"
    if os.path.exists(f"{F}/{sid}.pt") or not os.path.exists(f"{d}/meta.npz"): continue
    lock = open(f"{d}/.enc_lock", "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: continue
    if os.path.exists(f"{F}/{sid}.pt"): continue
    enc = enc or encoders.load(ENC, "cuda"); fr = np.load(f"{d}/frames.npy", mmap_mode="r"); XF = [x for x in ("fact0", "fact1") if os.path.exists(f"{d}/cf_{x}.npy")]; cf = {f: np.load(f"{d}/cf_{f}.npy", mmap_mode="r") for f in list(FAMS) + XF}
    out = dict(z=encoders.encode(enc, fr.reshape(-1, *fr.shape[2:]), 256).reshape(*fr.shape[:2], -1), encoder=ENC, **{f"cf_{f}": encoders.encode(enc, cf[f], 256) for f in list(FAMS) + XF})
    assert all(torch.isfinite(v.float()).all() for v in out.values() if torch.is_tensor(v)) and int((np.asarray(fr[:, ::40, ::16, ::16]).reshape(-1, 14 * 14 * 3).max(1) == 0).sum()) == 0
    np.savez_compressed(f"{F}/{sid}_sample.npz", frames=np.asarray(fr[:2, ::20]), **{f"cf_{f}": np.asarray(cf[f][:8]) for f in FAMS})
    for e2 in [x for x in os.environ.get("ENC2", "").split(",") if x]:      # A102: the same frames through further encoders, into <base>_<encoder>/feat (data linked)
        B2 = os.path.dirname(B) + "_" + e2; os.makedirs(f"{B2}/feat", exist_ok=True); enc2 = encoders.load(e2, "cuda")
        o2 = dict(z=encoders.encode(enc2, fr.reshape(-1, *fr.shape[2:]), 256).reshape(*fr.shape[:2], -1), encoder=e2, **{f"cf_{f}": encoders.encode(enc2, cf[f], 256) for f in list(FAMS) + XF}); del enc2
        if not os.path.exists(f"{B2}/data"): os.symlink(B, f"{B2}/data")
        torch.save(o2, f"{B2}/feat/{sid}.tmp"); os.replace(f"{B2}/feat/{sid}.tmp", f"{B2}/feat/{sid}.pt")
    torch.save(out, f"{F}/{sid}.tmp"); os.replace(f"{F}/{sid}.tmp", f"{F}/{sid}.pt"); del fr, cf
    for n in ["frames.npy"] + [f"cf_{f}.npy" for f in list(FAMS) + XF]: os.remove(f"{d}/{n}")
    print("encoded", sid, tuple(out["z"].shape), flush=True)
