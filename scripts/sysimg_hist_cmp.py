"""A94: paired comparison of predictor variants (results/sysimg_ab{TAG}.jsonl) with the history-1 fits of A93 on the same systems.
usage: python scripts/sysimg_hist_cmp.py _h2 _h4 ..."""
import json, sys
import numpy as np
def load(p):
    d = {}
    for l in open(p):
        x = json.loads(l)
        if x["id"] not in d or "physd" in x["res"]:
            if x.get("redump") and x["id"] in d: x["held_mse"], x["selected_steps"] = d[x["id"]]["held_mse"], d[x["id"]]["selected_steps"]
            d[x["id"]] = x
    return d
base = load("results/sysimg_ab.jsonl"); FAMS = ("support", "local", "uniform", "flip"); med = lambda v: float(np.median(v))
for tag in sys.argv[1:]:
    new = load(f"results/sysimg_ab{tag}.jsonl"); ids = sorted(set(new) & set(base)); print(f"== {tag}: {len(ids)} systems (paired with history 1)")
    for nm, D in (("h1", base), (tag, new)):
        print(f"  {nm:5s} held_mse {med([np.mean(D[i]['held_mse']) for i in ids]):.4f} step {med([np.median(D[i]['selected_steps']) for i in ids]):.0f}", end="")
        for sp in ("physd", "feat"):
            g = lambda k: med([np.mean([D[i]['res'][sp][f][k] for f in FAMS]) for i in ids])
            print(f" | {sp}: model {g('model'):+.3f} reuse {g('reuse'):.3f} best {g('best'):.3f} a* {g('alpha'):.2f} b* {g('beta'):.2f}", end="")
        print()
    print("  held_mse ratio new/h1 median", round(med([np.mean(new[i]['held_mse']) / np.mean(base[i]['held_mse']) for i in ids]), 3),
          "| reuse(physd) higher on", sum(np.mean([new[i]['res']['physd'][f]['reuse'] for f in FAMS]) > np.mean([base[i]['res']['physd'][f]['reuse'] for f in FAMS]) for i in ids), "of", len(ids),
          "| model(physd) higher on", sum(np.mean([new[i]['res']['physd'][f]['model'] for f in FAMS]) > np.mean([base[i]['res']['physd'][f]['model'] for f in FAMS]) for i in ids))
