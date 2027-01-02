"""A116 helper (CWM venv): readout of the query's starting frame minus its simulator state, per system with a stored readout.
-> $CLEAN_OUT/rho0/<id>.npy (n_queries, active coordinates), in raw units."""
import json, os, sys
import numpy as np, torch
import stable_pretraining as spt
B = os.environ.get("SYSBASE", "/var/tmp/cfrisk/sysimg_base"); W = os.environ.get("CLEAN_OUT", "/var/tmp/cfrisk/sysimg340_clean"); os.makedirs(f"{W}/rho0", exist_ok=True)
for sid in sorted(os.listdir(f"{B}/fits")):
    if not os.path.exists(f"{B}/fits/{sid}/readout.pt") or os.path.exists(f"{W}/rho0/{sid}.npy"): continue
    D = np.load(f"{B}/data/{sid}/meta.npz"); F = torch.load(f"{B}/feat/{sid}.pt"); Z = F["z"].float(); d = Z.shape[-1]; ze = Z[torch.tensor(D["demo"]), torch.tensor(D["t"])][D["ev"]]
    RO = torch.load(f"{B}/fits/{sid}/readout.pt", weights_only=False); pa = int(RO["active"].sum()); ro = spt.backbone.MLP(d, [1024, 1024, 1024, pa]); ro.load_state_dict(RO["state_dict"]); ro.eval()
    with torch.no_grad(): b0 = ro((ze - RO["xm"]) / RO["xs"]) * RO["ys"] + RO["ym"]
    np.save(f"{W}/rho0/{sid}.npy", (b0.numpy() - D["obs"][D["ev"]][:, RO["active"]]).astype(np.float32))
print(len(os.listdir(f"{W}/rho0")))
