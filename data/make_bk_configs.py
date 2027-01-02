"""PROTOCOL_BK: variants of the four published simulators (HandReach, FetchReach, Ball-in-Cup, BlueROV) as a population of
systems with competent one-step models. Writes one simulator configuration per variant into the benchmark repository's
experiments/configs/sims/ and appends the dataset entries to experiments/configs/datasets.yaml (additive; idempotent).
Varied: disturbance scale (x0.5, x2 of the published value), fresh share of the disturbance (iid_fraction 1.0 / 0.5), number of
factual episodes (2,048 / 8,192). Everything else, including behaviour policy, readouts and predictor recipe, is the published one.
usage: python data/make_bk_configs.py /var/tmp/cfrisk/cwm/repo  -> prints the dataset names; data/systems_bk.json"""
import json, sys, os
repo = sys.argv[1]; C = os.path.join(repo, "experiments/configs"); out = []
base_entry = {"hand": "{simulator: hand, anchor: 2, coordinates: [0, 1], readouts: hand}",
              "fetch": "{simulator: fetch, anchor: 2, coordinates: [0, 1, 2], readouts: fetch}",
              "cup": "{simulator: cup, anchor: 2, coordinates: [0, 1], readouts: cup}",
              "bluerov": "{simulator: bluerov, anchor: 2, coordinates: [3], readouts: bluerov}"}
yml = open(os.path.join(C, "datasets.yaml")).read(); add = ""
for si, sim in enumerate(["hand", "fetch", "cup", "bluerov"]):
    base = json.load(open(os.path.join(C, "sims", sim + ".json"))); k = 0
    for ds, dn in ((0.5, "d05"), (2.0, "d20")):
        for iid, inn in ((1.0, "i100"), (0.5, "i050")):
            for n, nn in ((2048, "n2k"), (8192, "n8k")):
                name = f"bk_{sim}_{dn}_{inn}_{nn}"; c = json.loads(json.dumps(base)); b = c["benchmark_design"]
                b["disturbance_scale"] = base["benchmark_design"]["disturbance_scale"] * ds; b["iid_fraction"] = iid
                c["innovation_variance"] = iid
                if "disturbance_scale" in c: c["disturbance_scale"] = b["disturbance_scale"]
                if "controller" in c: c["controller"]["controller_bias_scale"] = b["disturbance_scale"]; c["controller"]["innovation_variance"] = iid
                c["collection"]["seed"] = 3100000000 + 10000000 * si + 100000 * k; c["collection"]["parents"] = n
                c["population"]["seed"] = 3100000000 + 10000000 * si + 100000 * k + 50000
                c["population"]["parents"] = 128      # amendment 1: 128 evaluation parents for every variant (disk)
                p = os.path.join(C, "sims", name + ".json")
                if not os.path.exists(p): json.dump(c, open(p, "w"), indent=2)
                if ("\n" + name + ":") not in yml and (name + ":") not in add: add += f"{name}: {base_entry[sim]}\n"
                out.append(dict(name=name, simulator=sim, disturbance_mult=ds, iid_fraction=iid, episodes=n)); k += 1
if add: open(os.path.join(C, "datasets.yaml"), "a").write("# PROTOCOL_BK variants (added by cfrisk/data/make_bk_configs.py)\n" + add)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "systems_bk.json"), "w"), indent=1)
print(" ".join(o["name"] for o in out))
