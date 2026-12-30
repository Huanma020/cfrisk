"""A96: does system-level context help the prior on the image population? Task folds and leave-one-H-out only (the full
analysis is scripts/sysimg_main.py). env SYSCTX=0|1|2, VER, SYSIMG. -> results/sysimg_ctx.jsonl"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sysimg_main as sm
VER = os.environ.get("VER", "physd"); base, ab = dict(feat=(sm.S, "ab_feat"), physd=(sm.S, "ab_physd"), state=(sm.S + "/state", "ab"))[VER]; ns = sm.pop(base, "data/systems_img.json", ab); ids, SP = ns["ids"], ns["SP"]
R = {i: dict(id=i, H=SP[i]["H"], behaviour=SP[i]["behaviour"]) for i in ids}; tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk))
for v in range(5):
    tgt = [i for i in ids if tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v)]; F = sm.fit_all(ns, [i for i in ids if i not in tgt])
    for i in tgt: R[i]["tasks"] = ns["one"](i, F[:5])
for val in sorted({SP[i]["H"] for i in ids}):
    tgt = [i for i in ids if SP[i]["H"] == val]; F = sm.fit_all(ns, [i for i in ids if i not in tgt])
    for i in tgt: R[i]["lovo_H"] = ns["one"](i, F[:5])
open(os.path.join(sm.ROOT, "results/sysimg_ctx.jsonl"), "a").write(json.dumps(dict(exp="sysimg_ctx", version=VER, sysctx=int(os.environ.get("SYSCTX", 0)), n_sys=len(ids), systems=list(R.values()))) + "\n")
for part in ("tasks", "lovo_H"):
    for H in [None] + sorted({SP[i]["H"] for i in ids}):
        J = [i for i in ids if H is None or SP[i]["H"] == H]; m = lambda k: float(np.median([R[i][part][k] for i in J])); w = lambda k: int(sum(R[i][part]["full"] > R[i][part][k] for i in J))
        print(f"ctx{os.environ.get('SYSCTX', 0)} {VER} {part:7s} H={str(H):4s} n={len(J):3d} reuse {m('rr'):.3f} const {m('gconst'):.3f} a-only {m('alearn_b1'):.3f} b-only {m('a1_blearn'):.3f} prior {m('full'):.3f} best {m('oracle'):.3f} | prior > reuse {w('rr')} > const {w('gconst')} > a-only {w('alearn_b1')}", flush=True)
