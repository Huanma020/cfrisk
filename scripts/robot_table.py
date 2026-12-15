"""Markdown tables from results/robot_eval.jsonl: per task (mean over available seeds) AUROC top-20% event error and nAURC."""
import json, sys, collections, numpy as np
rows = [json.loads(l) for l in open("results/robot_eval.jsonl")]
last = {}
for r in rows: last[(r["task"], r["seed"])] = r
SC = ["act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord", "contacts_obs", "rankavg"]
FAMS = ["support", "local", "uniform", "flip"]
tasks = sorted(set(t for t, _ in last))
print("| task | seeds | top20 share | RR | OI | family | rr | oi | " + " | ".join(SC) + " |"); print("|" + "---|" * (8 + len(SC)))
for t in tasks:
    rs = [last[k] for k in last if k[0] == t]
    g = lambda f: np.mean([f(r) for r in rs])
    for f in FAMS:
        print(f"| {t} | {len(rs)} | {g(lambda r: r['result']['g2_pooled']['share_err_top20']):.2f} | {g(lambda r: r['result']['g2_pooled']['mean_e_rr']):.1f} | {g(lambda r: r['result']['g2_pooled']['mean_e_oi']):.1f} | {f} | "
              f"{g(lambda r: r['result'][f]['mean_e_rr']):.2f} | {g(lambda r: r['result'][f]['mean_e_oi']):.2f} | "
              + " | ".join("%.3f" % g(lambda r: r['result'][f][s]['auroc_top20_e']) for s in SC) + " |")
