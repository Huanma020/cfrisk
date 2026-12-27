"""Dev tuning harness for MetaCFR (ASSUMPTIONS A9). Fixed-config LOTO on a seed split; logs to results/meta_dev.jsonl.
Usage: python scripts/meta_dev.py --variants base bce ... [--split tune|check]"""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np, torch
from detect.meta import load, cols, G3_LIST, unit_rank
from features.factual import FEATS_V3, FEATS_AUX
FEATS_V4 = ["csens_01", "csens_05", "csens_05_max", "csens_prev", "csens_prev_max", "csens_rel"]   # scripts/feat_v4.py
from cfrisk_synth import auroc, naurc
from provenance import git_info

V1 = ["act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord", "contacts_obs"]
EVAL_TASKS = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]       # M9: extra tasks are training-only
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RAW_MU, RAW_SD = None, None


class _Stat(dict):
    def __getitem__(self, k): return np.array([dict.__getitem__(self, f) for f in k]) if isinstance(k, list) else dict.__getitem__(self, k)


def net(d_in, width, depth, drop):
    L, d = [], d_in
    for _ in range(depth): L += [torch.nn.Linear(d, width), torch.nn.SiLU()] + ([torch.nn.Dropout(drop)] if drop else []); d = width
    return torch.nn.Sequential(*L, torch.nn.Linear(d, 1)).to(DEV)


def fit_predict(cfg, Xtr, ytr, gtr, Xte_list, seed, wtr=None):
    torch.manual_seed(seed); g = torch.Generator(device="cpu").manual_seed(seed)
    m = net(Xtr.shape[1], cfg.get("width", 64), cfg.get("depth", 2), cfg.get("drop", 0.0))
    X = torch.tensor(Xtr, dtype=torch.float32, device=DEV); y = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    top = torch.tensor(gtr, dtype=torch.float32, device=DEV)
    W = torch.tensor(wtr / wtr.mean(), dtype=torch.float32, device=DEV) if wtr is not None else None
    steps = cfg.get("steps", 3000); opt = torch.optim.AdamW(m.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-4))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if cfg.get("cosine") else None
    loss_kind = cfg.get("loss", "mse")
    for _ in range(steps):
        i = torch.randint(0, len(X), (cfg.get("batch", 1024),), generator=g).to(DEV); out = m(X[i])[:, 0]
        if loss_kind == "mse": loss = ((out - y[i]) ** 2).mean()
        elif loss_kind == "bce":
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, top[i], weight=W[i] if W is not None else None)
        elif loss_kind == "mse+bce":
            loss = ((out - y[i]) ** 2).mean() + 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(out * 8 - 4, top[i])
        elif loss_kind == "pair":                                    # pairwise logistic ranking on the rank target
            j = torch.randint(0, len(X), (len(i),), generator=g).to(DEV); oj = m(X[j])[:, 0]
            s = torch.sign(y[i] - y[j]); loss = torch.nn.functional.softplus(-s * (out - oj)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if sch: sch.step()
    m.eval()
    with torch.no_grad(): return [m(torch.tensor(x, dtype=torch.float32, device=DEV))[:, 0].cpu().numpy() for x in Xte_list]


def featurize(d, cfg):
    fs = cfg.get("feats", "v1"); v4 = fs.endswith("v4"); fs = fs[:-2] if v4 else fs
    feats = V1 if fs == "v1" else V1 + FEATS_V3 if fs == "v1v3" else V1 + FEATS_V3 + FEATS_AUX if fs == "v1v3aux" else V1 + FEATS_AUX if fs == "v1aux" else V1 + FEATS_V3 + ["gh_abs", "cost_obs"] if fs == "v1v3dec" else FEATS_V3 + ["robs", "ens_contrast", "contrast_norm"] if fs == "v3core" else d["names"]
    if v4: feats = feats + FEATS_V4                        # A48
    X = cols(d, feats)
    if cfg.get("zl"): X = np.concatenate([X, d["zl"]], 1)   # A47: target-trained zero-label scores as inputs (within-file ranks)
    if cfg.get("raw"):                                     # A31 baseline: globally standardised log features, no within-file ranks
        X = (d["Xlog"][:, [d["names"].index(f) for f in feats]] - RAW_MU[feats]) / RAW_SD[feats]
    if cfg.get("nuis"):                                    # M8: proxy state-mismatch nuisance; twin queries have exactly 0
        X = np.concatenate([X, d.get("nuis", np.zeros(len(X)))[:, None]], 1)
    if cfg.get("ctx"):                                     # file-level context: mean of log features over the query set
        cx = d["ctx"][[d["names"].index(f) for f in feats if f in d["names"]]] if cfg.get("ctx") == 2 else d["ctx"][:len(feats)]
        X = np.concatenate([X, np.repeat(cx[None], len(X), 0)], 1)
    return X


def iw_resample(d, queries, cfg):
    """Discriminator proxy(0) vs query(1) on the v1 factual features; w = p/(1-p) clipped to [1/clip, clip];
    proxy rows resampled with replacement by w (same size). Uses only factual features of T's queries."""
    Xp = cols(d, V1); Xq = np.concatenate([cols(q, V1) for q in queries])
    X = np.concatenate([Xp, Xq]); g = np.concatenate([np.zeros(len(Xp)), np.ones(len(Xq))])
    lw = len(Xp) / len(Xq) * np.ones(len(Xq)); wtr = np.concatenate([np.ones(len(Xp)), lw])   # balance classes
    z = fit_predict(dict(loss="bce", steps=2000), X, g, g, [Xp], seed=123, wtr=wtr)[0]
    clip = cfg.get("iw_clip", 20.0); w = np.clip(np.exp(z), 1 / clip, clip)
    idx = np.random.default_rng(int(d["seed"])).choice(len(Xp), size=len(Xp), replace=True, p=w / w.sum())
    v = dict(d, X=d["X"][idx], e_rr=d["e_rr"][idx], nuis=d["nuis"][idx], y=None)
    v["y"] = unit_rank(np.log(np.maximum(v["e_rr"], 1e-12))); v["ess"] = float(w.sum() ** 2 / (w ** 2).sum() / len(w)); return v


def proxy_view(d, cfg):
    """M8b: choose the proxy label (raw | corr) and filter by neighbour rank / time gap; re-rank the target."""
    from detect.meta import unit_rank
    keep = np.ones(len(d["y"]), bool)
    if cfg.get("proxy_kmax"): keep &= d["k_rank"] <= cfg["proxy_kmax"]
    if cfg.get("proxy_dtmax") is not None and "dt" in d: keep &= d["dt"] <= cfg["proxy_dtmax"]
    e = d["e_corr"] if cfg.get("proxy_label") == "corr" else d["e_rr"]
    v = dict(d, X=d["X"][keep], e_rr=e[keep], nuis=d["nuis"][keep])
    v["y"] = unit_rank(np.log(np.maximum(v["e_rr"], 1e-12))); return v


VARIANTS = {
    "base": dict(),                                                    # = current chosen config (mlp 2x64, v1, mse, 3k)
    "base_s10k": dict(steps=10000, cosine=1),
    "wide": dict(width=256, depth=3, steps=10000, cosine=1),
    "bce": dict(loss="bce"),
    "pair": dict(loss="pair"),
    "msebce": dict(loss="mse+bce"),
    "ens5": dict(ens=5),
    "v2": dict(feats="v2"),
    "ctx": dict(ctx=1),
    "wide_drop": dict(width=256, depth=3, steps=10000, cosine=1, drop=0.1, wd=1e-3),
    # A31 learned baselines (cross-task, same ten features, no target data)
    # linear models get lr 1e-2 and 10k cosine steps so that they converge (3k steps at 1e-3 do not)
    "lin_bce": dict(depth=0, loss="bce", lr=1e-2, steps=10000, cosine=1),   # logistic regression on within-file ranks
    "lin_mse": dict(depth=0, lr=1e-2, steps=10000, cosine=1),               # linear rank regression
    "raw_mlp": dict(raw=1),                                                 # MLP on standardised log features, log-error target
    "raw_lin": dict(raw=1, depth=0, lr=1e-2, steps=10000, cosine=1),
    # MetaCFR-S members (PROTOCOL_FINAL): C2 on dump_robot, C3v3 on dump_v3
    "C2": dict(proxy="mix", nuis=1, w_proxy=1.0, loss="bce"),
    "C3v3": dict(feats="v1v3", ctx=1),
    # A53: the five extra tasks' dev seeds as additional twin-labelled source tasks (ten sources per target)
    "basex": dict(extra=1), "C2x": dict(proxy="mix", nuis=1, w_proxy=1.0, loss="bce", extra=1), "C3v3x": dict(feats="v1v3", ctx=1, extra=1),
    "C3v4": dict(feats="v1v3v4", ctx=2),                                    # A48: MetaCFR-C + interaction surrogates
    "C3ctx2": dict(feats="v1v3", ctx=2),
    "basev4": dict(feats="v1v4"),
    "C3zl": dict(feats="v1v3", ctx=1, zl=1),                                # A47: MetaCFR-C + zero-label scores as inputs
    "basezl": dict(zl=1),
    "stack": dict(stack=1),                                                 # A42 proxy-validated transfer
    "stack_src": dict(stack="src_only"),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", nargs="+", default=["base"])
    ap.add_argument("--split", default="tune"); ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_robot")
    ap.add_argument("--extra", default="", help="JSON dict for an ad-hoc variant named 'extra'")
    ap.add_argument("--intask", type=int, default=0); ap.add_argument("--save_preds", default=""); ap.add_argument("--proxy_dump", default="/var/tmp/cfrisk/dump_proxy"); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--train_seeds", default=""); ap.add_argument("--test_seeds", default="")
    ap.add_argument("--test_dump", default="", help="extra dump dir holding the test files (final run)")
    ap.add_argument("--test_proxy_dump", default="")
    ap.add_argument("--export", default="", help="A40: write the training/test arrays of each variant and target to this dir (for tree baselines) and skip fitting")
    ap.add_argument("--zl_feats", default="", help="A47: comma list of preds dirs (without tag) whose per-file predictions become input features")
    ap.add_argument("--zl_tag", default="")
    ap.add_argument("--train_tasks", default="", help="A39: restrict the twin-labelled source tasks (cross-simulator transfer); targets = the other eval tasks")
    ap.add_argument("--target_dump", default="", help="A31: test files of the held-out task come from this dump (WM variant)")
    ap.add_argument("--target_proxy_dump", default="")
    ap.add_argument("--new_targets", default="", help="A36: comma list of non-evaluation target tasks; train on all six evaluation tasks")
    ap.add_argument("--log", default="results/meta_dev.jsonl"); ap.add_argument("--target", default="rr", choices=["rr", "oi"])
    a = ap.parse_args(); seeds = range(0, 5) if a.split == "tune" else range(5, 10)
    TR_S = [int(x) for x in a.train_seeds.split(",")] if a.train_seeds else list(seeds)
    TE_S = [int(x) for x in a.test_seeds.split(",")] if a.test_seeds else list(seeds)
    seeds = sorted(set(TR_S) | set(TE_S))
    if a.extra: VARIANTS["extra"] = json.loads(a.extra)
    R = [d for d in load(a.dump) if d["seed"] in seeds]
    if a.test_dump:
        R += [d for d in load(a.test_dump) if d["seed"] in TE_S]
        for d in R: d.setdefault("src", a.test_dump if d["seed"] in TE_S and d["seed"] >= 20 else a.dump)
    RT = []
    if a.target_dump:                                      # A31: target-task files computed with a different world model
        RT = [dict(d, src=a.target_dump) for d in load(a.target_dump) if d["seed"] in TE_S]
        R = R + RT
    for d in R:                                            # log-feature file means (factual, unlabeled), rank-scaled across files later
        z = np.load(f"{d.get('src', a.dump)}/{d['task']}_s{d['seed']}_{d['family']}.npz"); d["ctx_raw"] = np.log(np.maximum(z["X"], 1e-12)).mean(0)
    for d in R:
        z = np.load(f"{d.get('src', a.dump)}/{d['task']}_s{d['seed']}_{d['family']}.npz"); d["Xlog"] = np.log(np.maximum(z["X"], 1e-12))
    global RAW_MU, RAW_SD
    L = np.concatenate([d["Xlog"] for d in R]); RAW_MU, RAW_SD = _Stat(zip(R[0]["names"], L.mean(0))), _Stat(zip(R[0]["names"], L.std(0) + 1e-8))
    C = np.stack([d["ctx_raw"] for d in R]); mu, sd = C.mean(0), C.std(0) + 1e-8
    for d in R: d["ctx"] = (d["ctx_raw"] - mu) / sd
    if a.zl_feats:                                         # A47
        for d in R:
            tag = a.zl_tag or ("tune" if d["seed"] < 5 else "check")
            P = [unit_rank(np.load(f"/var/tmp/cfrisk/preds/{n}_{tag}/{d['task']}_s{d['seed']}_{d['family']}.npy")) for n in a.zl_feats.split(",")]
            d["zl"] = np.stack(P + [unit_rank(np.sum(P, 0))], 1)
    PX = []
    if os.path.isdir(a.proxy_dump):
        PX = [dict(d, src=a.proxy_dump) for d in load(a.proxy_dump) if d["seed"] in TE_S]
        if a.test_proxy_dump: PX += [dict(d, src=a.test_proxy_dump) for d in load(a.test_proxy_dump) if d["seed"] in TE_S]
        if a.target_proxy_dump:                            # A31: replace proxy events by those of the variant world model
            PX = [dict(d, src=a.target_proxy_dump) for d in load(a.target_proxy_dump) if d["seed"] in TE_S]
        for d in PX:
            z = np.load(f"{d['src']}/{d['task']}_s{d['seed']}.npz"); sdist = z["state_dist"]
            d["nuis"] = sdist / np.median(sdist)
            for k in ("e_corr", "k_rank", "dt"):
                if k in z.files: d[k] = z[k]
            d["ctx"] = np.mean([r["ctx"] for r in (RT or R) if r["task"] == d["task"] and r["seed"] == d["seed"]], 0)  # task-seed context
    if a.target == "oi":                                   # A31: rank errors of the model prediction T_O instead of residual reuse
        for d in R + PX:
            d["e_rr"] = d["e_oi"]; d["y"] = unit_rank(np.log(np.maximum(d["e_oi"], 1e-12)))
    tasks = [t for t in EVAL_TASKS if any(d["task"] == t for d in R)]; rng = np.random.default_rng(0)   # M9: only eval tasks held out
    NEW = [t for t in a.new_targets.split(",") if t]
    if NEW: tasks = [t for t in NEW if any(d["task"] == t for d in R)]
    TRT = [t for t in a.train_tasks.split(",") if t]
    if TRT: tasks = [t for t in tasks if t not in TRT]
    for v in a.variants:
        cfg = VARIANTS[v]; t0 = time.time(); per = {}
        for T in tasks:
            if a.intask:   # diagnostic upper bound: train on the SAME task's seeds 0-2, test its seeds 3-4 (tune split only)
                tr = [d for d in R if d["task"] == T and d["seed"] <= 2]; te = [d for d in R if d["task"] == T and d["seed"] > 2]
            else:
                tr = [d for d in R if d["task"] != T and d["seed"] in TR_S and (cfg.get("extra") or d["task"] in EVAL_TASKS) and not d.get("src") == a.target_dump]
                if NEW: tr = [d for d in R if d["task"] in EVAL_TASKS and d["seed"] in TR_S and not d.get("src") == a.target_dump]
                if TRT: tr = [d for d in tr if d["task"] in TRT]
                te = [d for d in (RT or R) if d["task"] == T and d["seed"] in TE_S]
            if cfg.get("stack"):                           # A42: proxy-validated transfer (two stages)
                # stage 1: cross-system model on twin-labelled source tasks; stage 2: trained ONLY on the target's proxy events,
                # with the stage-1 score (within-set rank) as an extra input, so the target's logs decide how far to trust it.
                c1 = dict(feats="v1v3", ctx=1); c2 = dict(feats="v1v3", nuis=1, **cfg.get("stage2", {}))
                PXs = [proxy_view(d, cfg) for d in PX if d["task"] == T and d["seed"] in TE_S]
                X1 = np.concatenate([featurize(d, c1) for d in tr]); y1 = np.concatenate([d["y"] for d in tr])
                g1 = np.concatenate([(d["e_rr"] >= np.quantile(d["e_rr"], 0.8)).astype(float) for d in tr])
                o1 = fit_predict(c1, X1, y1, g1, [featurize(d, c1) for d in PXs + te], seed=a.seed0)
                s1 = [unit_rank(o)[:, None] for o in o1]; sp, st = s1[:len(PXs)], s1[len(PXs):]
                if cfg.get("stack") == "src_only": S = [x[:, 0] for x in st]
                else:
                    X2 = np.concatenate([np.concatenate([featurize(d, c2), q], 1) for d, q in zip(PXs, sp)]); y2 = np.concatenate([d["y"] for d in PXs])
                    g2 = np.concatenate([(d["e_rr"] >= np.quantile(d["e_rr"], 0.8)).astype(float) for d in PXs])
                    S = fit_predict(c2, X2, y2, g2, [np.concatenate([featurize(d, c2), q], 1) for d, q in zip(te, st)], seed=a.seed0)
                Xte = None
            px = "" if cfg.get("stack") else cfg.get("proxy", "")                      # "" | "only" (in-task proxy only) | "mix" (cross-task twin + in-task proxy)
            if px:
                PXs = [proxy_view(d, cfg) for d in PX if d["task"] == T and d["seed"] in TE_S]
                if cfg.get("proxy_iw"):                    # A12 item 2: match proxy events to the query features of T
                    PXs = [iw_resample(d, [q for q in te if q["seed"] == d["seed"]], cfg) for d in PXs]
                if px == "only": tr = []
                w_px = cfg.get("w_proxy", 1.0)
                rep = max(1, int(round(w_px * sum(len(d["y"]) for d in tr) / max(sum(len(d["y"]) for d in PXs), 1)))) if tr else 1
                tr = tr + PXs * rep
                if cfg.get("proxy_other"):                 # also proxy events of the training tasks
                    tr = tr + [proxy_view(d, cfg) for d in PX if d["task"] != T and d["seed"] in seeds]
            if not cfg.get("stack"):
                Xtr = np.concatenate([featurize(d, cfg) for d in tr]); ytr = np.concatenate([d["y"] for d in tr])
                if cfg.get("raw"):                             # raw baseline regresses the standardised log error itself
                    ytr = np.log(np.maximum(np.concatenate([d["e_rr"] for d in tr]), 1e-12)); ytr = (ytr - ytr.mean()) / ytr.std()
                gtr = np.concatenate([(d["e_rr"] >= np.quantile(d["e_rr"], 0.8)).astype(float) for d in tr])
                Xte = [featurize(d, cfg) for d in te]
                if a.export:                                   # A40: identical inputs and supervision for external learners
                    os.makedirs(a.export, exist_ok=True)
                    np.savez(f"{a.export}/{v}_{T}.npz", Xtr=Xtr.astype(np.float32), ytr=ytr.astype(np.float32), gtr=gtr.astype(np.float32),
                             grp=np.repeat(np.arange(len(tr)), [len(d["y"]) for d in tr]), Xte=np.concatenate(Xte).astype(np.float32),
                             te_len=np.array([len(x) for x in Xte]), te_name=np.array([f"{d['task']}_s{d['seed']}_{d['family']}" for d in te]))
                    continue
                P = [fit_predict(cfg, Xtr, ytr, gtr, Xte, seed=a.seed0 + s) for s in range(cfg.get("ens", 1))]
                S = [np.mean([p[k] for p in P], 0) for k in range(len(te))]
            if a.save_preds:                               # A12: per-query predictions for decision / stacking / conformal
                od = f"/var/tmp/cfrisk/preds/{a.save_preds}_{a.split if not a.test_seeds else ('final4' if min(TE_S) >= 50 else 'final3' if min(TE_S) >= 40 else 'final2' if min(TE_S) >= 30 else 'final')}"; os.makedirs(od, exist_ok=True)
                for s_, d in zip(S, te): np.save(f"{od}/{d['task']}_s{d['seed']}_{d['family']}.npy", s_)
            au = {"meta": np.mean([auroc(s, d["e_rr"] >= np.quantile(d["e_rr"], 0.8)) for s, d in zip(S, te)])}
            na = {"meta": np.mean([naurc(s, d["e_rr"], rng) for s, d in zip(S, te)])}
            for k in G3_LIST:
                sc = [(sum(d["X"][:, d["names"].index(f)] for f in ["ens_contrast", "contrast_norm", "ilo_coord"]) if k == "rankavg"
                       else d["X"][:, d["names"].index(k)]) for d in te]
                au[k] = np.mean([auroc(s, d["e_rr"] >= np.quantile(d["e_rr"], 0.8)) for s, d in zip(sc, te)])
                na[k] = np.mean([naurc(s, d["e_rr"], rng) for s, d in zip(sc, te)])
            b = max(G3_LIST, key=lambda k: au[k])
            per[T] = dict(meta=float(au["meta"]), best=b, margin=float(au["meta"] - au[b]),
                          naurc_meta=float(na["meta"]), naurc_min=float(min(na[k] for k in G3_LIST)))
        if a.export: print("exported", v, flush=True); continue
        mar = [p["margin"] for p in per.values()]
        summ = dict(mean_margin=float(np.mean(mar)), n_ge_003=int(sum(m >= 0.03 for m in mar)),
                    n_naurc=int(sum(p["naurc_meta"] < p["naurc_min"] for p in per.values())))
        print(f"{v:12s} {a.split}{'/intask' if a.intask else ''}/s{a.seed0}  mean margin {summ['mean_margin']:+.4f}  >=0.03 on {summ['n_ge_003']}/6  nAURC {summ['n_naurc']}/6  | "
              + " ".join(f"{T[:5]} {p['margin']:+.3f}" for T, p in per.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
        with open(os.path.join(ROOT, a.log), "a") as fh:
            fh.write(json.dumps(dict(exp="meta_dev", split=a.split, target=a.target, target_dump=a.target_dump, dump=a.dump, save_preds=a.save_preds, intask=a.intask, seed0=a.seed0, variant=v, cfg=cfg, per_task=per, **summ,
                                     time_s=time.time() - t0, gpu=torch.cuda.get_device_name() if DEV == "cuda" else "cpu", **git_info())) + "\n")


if __name__ == "__main__":
    main()
