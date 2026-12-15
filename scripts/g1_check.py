"""Gate G1 verdict (HANDOFF section 4). Thresholds are fixed here BEFORE seeing the G1 results and must not be edited.
Usage: python scripts/g1_check.py results/g1_torch.jsonl results/meta_g1.jsonl [--out results/gates.jsonl]"""
import json, sys, time, os, collections, hashlib
import numpy as np
TH_A_MARGIN, TH_A_COUNT, TH_B_COV, TH_C_LO, TH_C_HI = 0.02, 3, 0.89, 0.45, 0.55
runs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
runs = [r for r in runs if r.get("tag") == "g1"]
meta = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
meta = [m for m in meta if m["group"] == "mech"]
# (a)
diffs = {m["held_out"]: m["auroc"]["meta"] - m["auroc"]["act_dist"] for m in meta}
a_mean = float(np.mean(list(diffs.values()))); a_cnt = sum(d > 0 for d in diffs.values())
A = a_mean >= TH_A_MARGIN and a_cnt >= TH_A_COUNT
# (b)
covs = [(r["args"]["wall"], r["args"]["lam"], r["args"]["rot"], r["args"].get("contact", 0), r["args"]["policy"], r["args"]["seed"],
         r["result"]["support"]["conformal"]["cov_abs"]) for r in runs]
b_min = min(c[-1] for c in covs); B = b_min >= TH_B_COV
# (c) per run x family on rot; verdict on the mean per (policy, family) over seeds, per-run range reported too
cc = collections.defaultdict(list)
for r in runs:
    if r["args"]["rot"]:
        for f, v in r["result"].items():
            if isinstance(v, dict) and "ilo_true" in v: cc[(r["args"]["policy"], f)].append(v["ilo_true"]["auroc_top20_rho"])
c_means = {"%s/%s" % k: float(np.mean(v)) for k, v in cc.items()}
c_all = [x for v in cc.values() for x in v]
C = all(TH_C_LO <= m <= TH_C_HI for m in c_means.values())
rec = {"exp": "gate", "gate": "G1", "n_runs": len(runs), "n_meta": len(meta),
       "a": {"pass": bool(A), "mean_meta_minus_act_dist": a_mean, "n_higher": int(a_cnt), "per_mech": diffs},
       "b": {"pass": bool(B), "min_cov_abs_support": b_min, "n_cells": len(covs)},
       "c": {"pass": bool(C), "mean_per_policy_family": c_means, "per_run_min": min(c_all), "per_run_max": max(c_all),
             "per_run_all_in_range": all(TH_C_LO <= x <= TH_C_HI for x in c_all)},
       "thresholds": dict(a_margin=TH_A_MARGIN, a_count=TH_A_COUNT, b_cov=TH_B_COV, c=[TH_C_LO, TH_C_HI]),
       "git": None, "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
print(json.dumps(rec, indent=1))
if "--out" in sys.argv:
    with open(sys.argv[sys.argv.index("--out") + 1], "a") as fh: fh.write(json.dumps(rec) + "\n")
