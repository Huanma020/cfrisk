"""A40: tree-ensemble and learning-to-rank baselines on exactly the arrays the MetaCFR members train on
(scripts/meta_dev.py --export). Runs in ~/envs/cfrisk-gbdt (scikit-learn, xgboost, lightgbm, catboost; no torch).
  python scripts/gbdt_baseline.py --export DIR --variant base --models xgb_reg lgbm_reg cat_reg rf xgb_rank --tag tune
Writes per-file predictions to /var/tmp/cfrisk/preds/G{model}{sfx}_{tag}/ (scored by scripts/compare_report.py) and one
JSON line per model and target to results/gbdt.jsonl. Hyper-parameters are fixed defaults (no tuning on any split)."""
import argparse, glob, json, os, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--export", required=True); ap.add_argument("--variant", required=True); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--tag", required=True); ap.add_argument("--sfx", default=""); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_rows", type=int, default=0); ap.add_argument("--log", default="results/gbdt.jsonl"); ap.add_argument("--gpu", type=int, default=1)
a = ap.parse_args(); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XGB = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=50, tree_method="hist",
           device="cuda" if a.gpu else "cpu", random_state=a.seed)


def fit(model, X, y, g, grp):
    if model == "xgb_reg":
        import xgboost as xgb; return xgb.XGBRegressor(**XGB).fit(X, y).predict
    if model == "xgb_cls":
        import xgboost as xgb; m = xgb.XGBClassifier(**XGB).fit(X, g); return lambda Z: m.predict_proba(Z)[:, 1]
    if model == "xgb_rank":                                 # LambdaMART-style pairwise ranking within files, graded by error decile
        import xgboost as xgb; o = np.argsort(grp, kind="stable"); rel = np.minimum((y[o] * 10).astype(int), 9)
        m = xgb.XGBRanker(objective="rank:pairwise", lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=4, **XGB)
        return m.fit(X[o], rel, group=np.bincount(grp[o])[np.unique(grp[o])]).predict
    if model == "lgbm_reg":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 min_child_samples=50, random_state=a.seed, n_jobs=8, verbose=-1).fit(X, y).predict
    if model == "cat_reg":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6, random_seed=a.seed, verbose=0, thread_count=8,
                                 task_type="GPU" if a.gpu else "CPU").fit(X, y).predict
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor
        i = np.random.default_rng(a.seed).choice(len(X), min(len(X), 300000), replace=False)   # subsample: forests do not need all rows
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=50, max_features=0.5, n_jobs=8, random_state=a.seed).fit(X[i], y[i]).predict
    raise ValueError(model)


for f in sorted(glob.glob(f"{a.export}/{a.variant}_*.npz")):
    z = np.load(f, allow_pickle=True); T = os.path.basename(f)[len(a.variant) + 1:-4]
    X, y, g, grp = z["Xtr"], z["ytr"], z["gtr"], z["grp"]
    if a.max_rows and len(X) > a.max_rows:
        i = np.random.default_rng(a.seed).choice(len(X), a.max_rows, replace=False); X, y, g, grp = X[i], y[i], g[i], grp[i]
    for model in a.models:
        t0 = time.time(); pred = fit(model, X, y, g, grp)(z["Xte"])
        od = f"/var/tmp/cfrisk/preds/G{model}{a.sfx}_{a.tag}"; os.makedirs(od, exist_ok=True); k = 0
        for n, L in zip(z["te_name"], z["te_len"]): np.save(f"{od}/{n}.npy", pred[k:k + L]); k += L
        rec = dict(exp="gbdt", model=model, variant=a.variant, target=T, tag=a.tag, sfx=a.sfx, n_train=int(len(X)), d=int(X.shape[1]), wall_s=time.time() - t0)
        open(os.path.join(ROOT, a.log), "a").write(json.dumps(rec) + "\n"); print(model, a.variant, T, f"{time.time() - t0:.0f}s n={len(X)}", flush=True)
