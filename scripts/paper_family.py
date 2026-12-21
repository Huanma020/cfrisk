"""Per-query-family held-out analysis (seeds 20-29, evaluation only): AUROC of MetaCFR-S, ens_contrast and the best
single score per family (best chosen per task x family after seeing results), averaged over seeds; and the margin."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from paper_figs import load_final, auroc, SINGLE, TASKS, FAMS
from provenance import git_info
F = load_final(); out = {}
for f in FAMS:
    out[f] = {}
    for T in TASKS:
        D = [d for d in F if d["task"] == T and d["fam"] == f]
        A = {k: float(np.mean([auroc(d["S"][k], d["e"]) for d in D])) for k in SINGLE + ["meta"]}
        b = max(SINGLE, key=A.get); out[f][T] = dict(meta=A["meta"], ens=A["ens_contrast"], act=A["act_dist"], best=b, best_au=A[b], margin=A["meta"] - A[b],
                                                  share=float(np.mean([np.sort(d["e"])[::-1][:int(0.2 * len(d["e"]))].sum() / d["e"].sum() for d in D])))
    m = np.mean([out[f][T]["margin"] for T in TASKS]); n = sum(out[f][T]["margin"] > 0 for T in TASKS)
    print(f"{f:8s} mean margin {m:+.4f}  positive {n}/6  | " + " ".join(f"{T[:5]} {out[f][T]['meta']:.3f}/{out[f][T]['best_au']:.3f}({out[f][T]['best'][:8]})" for T in TASKS))
open(os.path.join(ROOT, "results/paper_figs.jsonl"), "a").write(json.dumps(dict(exp="paper_family", res=out, **git_info())) + "\n")
