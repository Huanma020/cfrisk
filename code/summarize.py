"""Summarise cfrisk_synth.jsonl into markdown tables (mean over seeds). Usage: python3 summarize.py IN.jsonl [--tag day1]"""
import json, sys, collections, math
path = sys.argv[1]; tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else None
rows = [json.loads(l) for l in open(path)]
if tag: rows = [r for r in rows if r.get("tag") == tag]
def cfg(r):
    a = r["args"]
    mech = "rot%.2g" % a["rot"] if a["rot"] else (("contact" if a.get("contact", 0) > 0 else "wall") if a["wall"] is not None else "lam%.2g" % a["lam"])
    return (mech, a["policy"], a["p"])
SC = ["act_dist", "contrast_norm", "ens_pred", "knn", "ens_contrast", "ilo_coord", "cfr", "cfr_cond", "rankavg", "pair_ens", "oracle"]
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    for fam, res in r["result"].items():
        if not isinstance(res, dict): continue
        k = cfg(r) + (fam,)
        for s in SC:
            agg[k]["au_" + s].append(res[s]["auroc_top20_q"]); agg[k]["na_" + s].append(res[s]["naurc_e"])
        sw = res["switch"]
        for kk in ["always_rr", "always_oi", "cfr_switch", "oracle_q_switch"]: agg[k]["sw_" + kk].append(sw[kk])
        for kk in ["cov_abs", "cov_nrm", "tight_nrm"]: agg[k][kk].append(res["conformal"][kk])
        agg[k]["share_int"].append(res["share_interaction"]); agg[k]["worse"].append(res["frac_rr_worse"])
m = lambda v: sum(x for x in v if x == x) / max(1, sum(1 for x in v if x == x))
print("## AUROC (top-20% query risk), mean over seeds\n")
print("| mech | policy | p | family | n | share_int | RR worse | " + " | ".join(SC) + " |")
print("|" + "---|" * (7 + len(SC)))
for k in sorted(agg):
    g = agg[k]
    print("| %s | %s | %d | %s | %d | %.2f | %.2f | " % (k + (len(g["share_int"]), m(g["share_int"]), m(g["worse"])))
          + " | ".join("%.3f" % m(g["au_" + s]) for s in SC) + " |")
print("\n## Selective risk (normalised AURC on event error: 0 oracle, 1 random), switching and conformal\n")
print("| mech | policy | p | family | nAURC ens_contrast | nAURC act_dist | nAURC cfr | err RR | err OI | err switch | err oracle switch | cov abs | cov nrm | U^2/err nrm |")
print("|" + "---|" * 14)
for k in sorted(agg):
    g = agg[k]
    print("| %s | %s | %d | %s | " % k + " | ".join("%.3f" % m(g[x]) for x in
          ["na_ens_contrast", "na_act_dist", "na_cfr", "sw_always_rr", "sw_always_oi", "sw_cfr_switch", "sw_oracle_q_switch", "cov_abs", "cov_nrm", "tight_nrm"]) + " |")
