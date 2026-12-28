"""A89: the CWM paper's own numbers for one dataset (official evaluate.score + evaluate.summarize + the four gates), to check
our reproduction before measuring anything of ours. usage: python scripts/cwm_official.py DATASET  -> results/cwm_official.jsonl"""
import json, os, sys
from cwm import evaluate, registry
sys.path.insert(0, str(registry.REPO / "experiments" / "4_evaluate")); import score as S
ds, enc = sys.argv[1], "dinov2s_cls"; d = registry.dataset(ds); g = f"{ds}_{enc}_h1"; out = registry.OUT / "scores" / g; pop = registry.data(d["population"], "population")
if not (out / "fits.json").exists(): evaluate.score(out, [registry.OUT / "fits" / f"{g}_s{s}" / "fit.pt" for s in range(3)], pop, registry.features(d["population"], enc, population=True), S.readouts(d, enc), "cuda")
q = registry.OUT / "qualification" / ds / f"{enc}.json"
if not q.exists() and d["readouts"] == ds:
    evaluate.qualify(q, pop, registry.features(ds, enc, population=True), d["coordinates"], registry.readout(ds, enc, "state"), registry.readout(d.get("epsilon_readout", ds), enc, "epsilon"))
r = evaluate.summarize(out, pop, q if q.exists() else None); p = r["groups"]["primary"]
line = dict(exp="cwm_official", dataset=ds, encoder=enc, qualified=r.get("qualified"), epsilon_recovery=r.get("epsilon_recovery"), held_mse=r["held_mse"], selected_steps=r["selected_steps"], **{k: dict(r2=p[k]["r2"], ci95=p[k].get("ci95")) for k in ("feature", "readout", "predictor", "copy", "shuffled", "oracle", "ideal")}, rho=p["ideal"]["rho"])
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/cwm_official.jsonl"), "a").write(json.dumps(line) + "\n")
print(ds, "qualified", line["qualified"], "| cf R2: CWM feature", round(p["feature"]["r2"], 3), "readout", round(p["readout"]["r2"], 3), "predictor", round(p["predictor"]["r2"], 3), "copy", round(p["copy"]["r2"], 3), "oracle w/o outcome", round(p["oracle"]["r2"], 3), "ideal", round(p["ideal"]["r2"], 3))
