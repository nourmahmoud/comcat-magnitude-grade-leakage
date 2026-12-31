import sys, os, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE
import rv_common as rc
from rv_common import Ctx, met, SEED, MODELS

csv, out, parts = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
PATHA = os.path.join(os.path.dirname(out.rstrip("\\/")), "pathA")
raw = rc.load_raw(csv)
C = Ctx(raw)
tr, te = C.tr_idx, C.te_idx
yte = C.y[te]
NAMES = {"MAJ": "Always High", "LOOKUP": "Lookup table", "FORMULA": "Formula"}


def dump(name, R):
    json.dump(R, open(os.path.join(out, f"20_{name}.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("saved", name, flush=True)


def summ(vals):
    a = np.array(vals, dtype=float)
    return {"mean": round(float(a.mean()), 2), "sd": round(float(a.std(ddof=1)), 2) if len(a) > 1 else 0.0,
            "min": round(float(a.min()), 2), "max": round(float(a.max()), 2)}


def cv_run(ctx, name, set_name, **kw):
    acc, f1 = [], []
    for a, b in ctx.folds():
        p = ctx.learned(name, a, b, set_name, **kw)[0]
        r = met(ctx.y[b], p, False); acc.append(r["acc"]); f1.append(r["f1_macro"])
    return {"acc": acc, "f1_macro": f1, "acc_mean": round(float(np.mean(acc)), 2), "acc_sd": round(float(np.std(acc, ddof=1)), 2),
            "f1_macro_mean": round(float(np.mean(f1)), 2), "f1_macro_sd": round(float(np.std(f1, ddof=1)), 2), "fold5_acc": acc[-1]}


def macro_f1_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    pp, ap = cm.sum(-2), cm.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(pp > 0, tp / pp, 0.0); Rr = np.where(ap > 0, tp / ap, 0.0)
        F = np.where(P + Rr > 0, 2 * P * Rr / (P + Rr), 0.0)
    return F.mean(-1) * 100, tp.sum(-1) / cm.sum((-2, -1)) * 100


if "pred" in parts:
    R = {}
    P = {r: C.rule(r, tr, te) for r in ["MAJ", "LOOKUP", "FORMULA"]}
    for s in ["S1", "S2", "S3"]:
        for m in MODELS:
            P[f"{s}|{m}"] = C.learned(m, tr, te, s)[0]
            print("pred", s, m, met(yte, P[f"{s}|{m}"], False)["acc"], flush=True)
    P["S4|LGBM"] = C.learned("LGBM", tr, te, "S4")[0]
    np.savez_compressed(os.path.join(out, "20_pred.npz"), y=yte, te=te, **{k.replace("|", "__"): v for k, v in P.items()})
    ref = json.load(open(os.path.join(PATHA, "09_temporal.json")))
    R["check_vs_table5"] = {k: [met(yte, v, False)["acc"], ref[k]["acc"]] for k, v in P.items()}
    R["all_match_table5"] = all(abs(a - b) < 1e-9 for a, b in R["check_vs_table5"].values())
    print("matches table 5:", R["all_match_table5"], flush=True)
    R["per_class"] = {k: {"precision": met(yte, v)["precision_per_class"], "recall": met(yte, v)["recall_per_class"],
                          "f1": met(yte, v)["f1_per_class"]} for k, v in P.items()}
    wk = ((C.df["time"].iloc[te] - rc.TRAIN_END).dt.days // 7).values
    W = int(wk.max()) + 1
    rng = np.random.default_rng(SEED)
    B = 2000
    idx = rng.integers(0, W, size=(B, W))
    CMW = {}
    for k, v in P.items():
        cmw = np.zeros((W, 3, 3)); np.add.at(cmw, (wk, yte, v), 1); CMW[k] = cmw
    boot = {}
    DIST = {}
    for k, cmw in CMW.items():
        cms = cmw[idx].sum(1)
        f1d, accd = macro_f1_cm(cms)
        DIST[k] = (accd, f1d)
        boot[k] = {"acc_ci": [round(float(np.percentile(accd, 2.5)), 2), round(float(np.percentile(accd, 97.5)), 2)],
                   "f1_macro_ci": [round(float(np.percentile(f1d, 2.5)), 2), round(float(np.percentile(f1d, 97.5)), 2)]}
    R["bootstrap_weeks"] = {"n_weeks": W, "B": B, "ci": boot}
    pairs = [("S1|LGBM", "LOOKUP"), ("S1|LGBM", "S4|LGBM"), ("S4|LGBM", "LOOKUP"), ("S1|LGBM", "S1|XGB"),
             ("S1|DNN", "S1|LGBM"), ("LOOKUP", "FORMULA"), ("S3|XGB", "S3|LR"), ("S3|RF", "S3|LGBM")]
    pr = []
    for p1, p2 in pairs:
        c1, c2 = P[p1] == yte, P[p2] == yte
        b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
        pm = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c > 0 else 1.0
        da, df1 = DIST[p1][0] - DIST[p2][0], DIST[p1][1] - DIST[p2][1]
        pr.append({"pair": f"{p1} vs {p2}", "acc_diff": round(float((c1.mean() - c2.mean()) * 100), 2),
                   "f1_diff": round(float(met(yte, P[p1], False)["f1_macro"] - met(yte, P[p2], False)["f1_macro"]), 2),
                   "only_first_correct": b, "only_second_correct": c, "mcnemar_exact_p": pm,
                   "acc_diff_ci": [round(float(np.percentile(da, 2.5)), 2), round(float(np.percentile(da, 97.5)), 2)],
                   "f1_diff_ci": [round(float(np.percentile(df1, 2.5)), 2), round(float(np.percentile(df1, 97.5)), 2)]})
        print(pr[-1], flush=True)
    R["paired"] = pr
    yrs = C.df["year"].values[te]
    R["by_year"] = {k: {int(yr): {"acc": met(yte[yrs == yr], v[yrs == yr], False)["acc"],
                                  "f1_macro": met(yte[yrs == yr], v[yrs == yr], False)["f1_macro"]} for yr in sorted(set(yrs))}
                    for k, v in P.items() if k in ("MAJ", "LOOKUP", "FORMULA", "S1|LGBM", "S3|LGBM", "S3|XGB", "S3|LR", "S3|RF")}
    dte = C.df.iloc[te]
    is_mb = (dte["magType"] == "mb").values
    near = is_mb & dte["magNst"].isin(list(range(11, 17)) + list(range(28, 35))).values
    R["mb_test"] = {k: {"all_mb_acc": round(float((v[is_mb] == yte[is_mb]).mean() * 100), 2),
                        "near_cutoff_acc": round(float((v[near] == yte[near]).mean() * 100), 2)}
                    for k, v in P.items() if k in ("LOOKUP", "FORMULA", "S1|LGBM", "S1|XGB", "S1|DT", "S1|RF", "S4|LGBM")}
    R["mb_test"]["n"] = {"mb": int(is_mb.sum()), "near": int(near.sum())}
    sub = C.df.iloc[tr]; sub = sub[sub["magType"] == "mb"]
    cmb = rc.c_fit(sub["magNst"].values, sub["magError"].values)
    dmb = dte[is_mb]
    res = dmb["magError"].values - cmb / np.sqrt(dmb["magNst"].values)
    R["mb_test_residual_spearman"] = {c: round(float(stats.spearmanr(res, dmb[c], nan_policy="omit").correlation), 3)
                                      for c in ["mag", "magNst", "depth", "gap", "latitude", "longitude", "rms", "dmin"]}
    kk = dmb["magError"].values * np.sqrt(dmb["magNst"].values)
    R["mb_test_k_by_mag"] = {lab: round(float(np.median(kk[(dmb["mag"].values >= lo) & (dmb["mag"].values < hi)])), 4)
                             for lab, lo, hi in [("4.5-4.9", 0, 4.95), ("5.0-5.4", 4.95, 5.45), ("5.5+", 5.45, 10)]}
    print("mb test", R["mb_test"], R["mb_test_residual_spearman"], R["mb_test_k_by_mag"], flush=True)
    cv = json.load(open(os.path.join(PATHA, "09_cv.json")))
    tt = cv["ttests"]
    p = np.array([t["p_corrected"] for t in tt]); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
    R["holm"] = [{"pair": t["pair"], "p_corrected": t["p_corrected"], "p_holm": round(float(a), 4)} for t, a in zip(tt, adj)]
    print("holm", R["holm"], flush=True)
    dump("pred", R)

if "seeds" in parts:
    R = {}
    for s in ["S1", "S2", "S3"]:
        for m in ["LR", "DT", "RF", "XGB", "LGBM"]:
            runs = []
            for sd in [42, 1, 2, 3, 4]:
                r = met(yte, C.learned(m, tr, te, s, seed=sd)[0], False); r["seed"] = sd; runs.append(r)
            R[f"{s}|{m}"] = {"runs": runs, "acc": summ([r["acc"] for r in runs]), "f1_macro": summ([r["f1_macro"] for r in runs])}
            print("seeds", s, m, R[f"{s}|{m}"]["acc"], R[f"{s}|{m}"]["f1_macro"], flush=True)
    sd9 = json.load(open(os.path.join(PATHA, "09_seeds.json")))
    for s in ["S1", "S2", "S3"]:
        runs = sd9[s]["runs"]
        R[f"{s}|DNN"] = {"runs": runs, "acc": summ([r["acc"] for r in runs]), "f1_macro": summ([r["f1_macro"] for r in runs]),
                         "source": "09_seeds.json"}
    dump("seeds", R)

if "dnnT" in parts:
    R = {}
    for s in ["S1", "S2", "S3"]:
        R[f"{s}|cv"] = cv_run(C, "DNN", s, es="temporal")
        print("dnnT cv", s, R[f"{s}|cv"], flush=True)
        runs = []
        for sd in [42, 1, 2, 3, 4]:
            p, t, info = C.learned("DNN", tr, te, s, seed=sd, es="temporal")
            r = met(yte, p, sd == 42); r["seed"] = sd; r.update(info); r["time_s"] = round(t, 1); runs.append(r)
            print("dnnT test", s, sd, r["acc"], r["f1_macro"], info, flush=True)
        R[f"{s}|test"] = {"runs": runs, "acc": summ([r["acc"] for r in runs]), "f1_macro": summ([r["f1_macro"] for r in runs])}
    dump("dnnT", R)

if "nst" in parts:
    R = {}
    jobs = [("S1+ind", m, True) for m in MODELS] + [("S2+ind", m, True) for m in MODELS] + [("S1n", m, True) for m in MODELS] + \
           [("S1", m, False) for m in ["XGB", "LGBM"]] + [("S2", m, False) for m in ["XGB", "LGBM"]]
    for s, m, imp in jobs:
        key = f"{s}{'' if imp else ' native'}|{m}"
        r = cv_run(C, m, s, impute=imp)
        r["test"] = met(yte, C.learned(m, tr, te, s, impute=imp)[0])
        R[key] = r
        print("nst", key, "cv", r["acc"], "test", r["test"]["acc"], r["test"]["f1_macro"], flush=True)
    R["n_inputs"] = {k: len(C.SETS[k]) for k in ["S1+ind", "S2+ind", "S1n"]}
    dump("nst", R)

if "tune" in parts:
    import lightgbm as lgb
    k = int(round(len(tr) * 0.8))
    fit_i, val_i = tr[:k], tr[k:]
    R = {"fit_rows": int(len(fit_i)), "val_rows": int(len(val_i)),
         "val_start": str(C.df["time"].iloc[val_i[0]].date()), "val_end": str(C.df["time"].iloc[val_i[-1]].date())}
    GRID = {"LR": [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]],
            "DT": [{"max_depth": d} for d in [5, 10, 15, 20, None]],
            "RF": [{"max_depth": d, "min_samples_leaf": l} for d in [10, 20, None] for l in [1, 5]],
            "XGB": [{}] + [{"learning_rate": lr, "max_depth": d} for lr in [0.03, 0.1] for d in [4, 6, 10]],
            "LGBM": [{}] + [{"learning_rate": lr, "max_depth": d, "num_leaves": 15 if d == 4 else 31} for lr in [0.03, 0.1] for d in [4, 6, 10]],
            "DNN": [{"units": u, "dropout": dr} for u in [(64, 32, 16), (256, 128, 64)] for dr in [0.4, 0.2]]}
    for s in ["S1", "S3"]:
        Af, Av = C.prep(fit_i, val_i, C.SETS[s]); yf, yv = C.y[fit_i], C.y[val_i]
        A, Bt = C.prep(tr, te, C.SETS[s]); ya = C.y[tr]
        for m in MODELS:
            t0 = time.time(); cand = []
            for hp in GRID[m]:
                hp = dict(hp)
                if m == "DNN":
                    _, info = rc.dnn_temporal(A, ya, A[:1], SEED, refit=False, **hp)
                    cand.append({"hp": hp, "val_f1": info["val_f1_macro"], "val_acc": info["val_acc"], "best_epoch": info["best_epoch"]})
                    continue
                if m in ("XGB", "LGBM") and hp:
                    hp.update({"n_estimators": 2000})
                    mdl = rc.make_model(m, SEED, True, dict(hp, esr=50) if m == "XGB" else hp)
                    if m == "XGB":
                        mdl.fit(Af, yf, sample_weight=compute_sample_weight("balanced", yf), eval_set=[(Av, yv)],
                                sample_weight_eval_set=[compute_sample_weight("balanced", yv)], verbose=False)
                        hp["n_estimators"] = int(mdl.best_iteration) + 1
                    else:
                        mdl.fit(Af, yf, eval_set=[(Av, yv)], eval_sample_weight=[compute_sample_weight("balanced", yv)],
                                eval_metric="multi_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])
                        hp["n_estimators"] = int(mdl.best_iteration_)
                    pv = np.asarray(mdl.predict(Av)).astype(int).ravel()
                else:
                    pv = rc.fit_predict(m, Af, yf, Av, SEED, True, hp)[0]
                cand.append({"hp": hp, "val_f1": round(f1_score(yv, pv, average="macro") * 100, 2), "val_acc": round(float((pv == yv).mean() * 100), 2)})
            best = max(cand, key=lambda c: c["val_f1"])
            hp = {kk: (tuple(v) if isinstance(v, list) else v) for kk, v in best["hp"].items()}
            if m == "DNN":
                p, info = rc.dnn_temporal(A, ya, Bt, SEED, refit=True, **hp)
            else:
                p = rc.fit_predict(m, A, ya, Bt, SEED, True, hp)[0]
            R[f"{s}|{m}"] = {"candidates": cand, "chosen": best["hp"], "test": met(yte, p), "seconds": round(time.time() - t0, 1)}
            print("tune", s, m, "chosen", best["hp"], "val f1", best["val_f1"], "test", R[f"{s}|{m}"]["test"]["acc"],
                  R[f"{s}|{m}"]["test"]["f1_macro"], R[f"{s}|{m}"]["seconds"], "s", flush=True)
    dump("tune", R)

if "pca" in parts:
    R = {}
    A, B = C.prep(tr, te, C.SETS["S1"]); ya = C.y[tr]
    ss = StandardScaler().fit(A); Az, Bz = ss.transform(A), ss.transform(B)
    pca = PCA(n_components=0.90, random_state=SEED).fit(Az)
    Ap, Bp = pca.transform(Az), pca.transform(Bz)
    cols = C.SETS["S1"]
    var = Az.var(0)
    comm = np.where(var > 0, (pca.components_ ** 2 * pca.explained_variance_[:, None]).sum(0) / np.where(var > 0, var, 1), np.nan)
    jn, jm = cols.index("magNst"), cols.index("magType_mb")
    lo = np.abs(pca.components_[:, jn])
    R["pca"] = {"n_components": int(pca.n_components_), "explained": round(float(pca.explained_variance_ratio_.sum() * 100), 2),
                "magNst_variance_kept_pct": round(float(comm[jn] * 100), 2), "mb_variance_kept_pct": round(float(comm[jm] * 100), 2),
                "magNst_max_abs_loading": round(float(lo.max()), 3), "magNst_max_component": int(lo.argmax()) + 1,
                "magNst_component_var_share": round(float(pca.explained_variance_ratio_[lo.argmax()] * 100), 2),
                "magNst_loading_pc1": round(float(pca.components_[0, jn]), 3),
                "median_variance_kept_pct": round(float(np.nanmedian(comm) * 100), 2)}
    print("pca", R["pca"], flush=True)
    As, ys = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(Az, ya)
    Aps, yps = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(Ap, ya)
    ref = json.load(open(os.path.join(PATHA, "09_temporal.json")))
    for m in ["LR", "DT", "RF", "XGB", "LGBM"]:
        R[f"PCA|{m}"] = met(yte, rc.fit_predict(m, Ap, ya, Bp, SEED, True)[0])
        R[f"SMOTE|{m}"] = met(yte, rc.fit_predict(m, As, ys, Bz, SEED, False)[0])
        R[f"PCA_SMOTE|{m}"] = met(yte, rc.fit_predict(m, Aps, yps, Bp, SEED, False)[0])
        R[f"PCA_SMOTE|{m}"]["paper_table6_acc"] = ref[f"PCA_SMOTE|{m}"]["acc"]
        R[f"RAW|{m}"] = {k: ref[f"S1|{m}"][k] for k in ["acc", "f1_macro", "f1_weighted"]}
        print("pca", m, "raw", R[f"RAW|{m}"]["acc"], "pca", R[f"PCA|{m}"]["acc"], "smote", R[f"SMOTE|{m}"]["acc"],
              "both", R[f"PCA_SMOTE|{m}"]["acc"], "(table 6:", ref[f"PCA_SMOTE|{m}"]["acc"], ")", flush=True)
    R["RAW|DNN"] = {k: ref["S1|DNN"][k] for k in ["acc", "f1_macro", "f1_weighted"]}
    R["PCA|DNN"] = met(yte, rc.dnn_random(Ap, ya, Bp, SEED, cw=True)[0])
    R["SMOTE|DNN"] = met(yte, rc.dnn_random(Az, ya, Bz, SEED, cw=False, smote=True)[0])
    R["PCA_SMOTE|DNN"] = met(yte, rc.dnn_random(Ap, ya, Bp, SEED, cw=False, smote=True)[0])
    print("pca DNN", R["PCA|DNN"]["acc"], R["SMOTE|DNN"]["acc"], R["PCA_SMOTE|DNN"]["acc"], flush=True)
    dump("pca", R)

if "thr" in parts:
    R = {}
    for lo, hi in [(0.08, 0.12), (0.10, 0.15), (0.10, 0.20), (0.12, 0.18), (0.15, 0.25)]:
        Ct = Ctx(raw, lo, hi)
        yt = Ct.y[Ct.te_idx]
        r = {"test_shares": [round(float((yt == k).mean() * 100), 2) for k in range(3)]}
        for rn in ["MAJ", "LOOKUP", "FORMULA"]:
            r[rn] = met(yt, Ct.rule(rn, Ct.tr_idx, Ct.te_idx), False)
        for s in ["S1", "S3"]:
            r[f"{s}|LGBM"] = met(yt, Ct.learned("LGBM", Ct.tr_idx, Ct.te_idx, s)[0], False)
        R[f"{lo:.2f}/{hi:.2f}"] = r
        print("thr", lo, hi, r["test_shares"], {k: (v["acc"], v["f1_macro"]) for k, v in r.items() if k != "test_shares"}, flush=True)
    from lightgbm import LGBMRegressor
    e = C.df["magError"].values
    ytr, yts = e[tr], e[te]
    reg = {"median": np.full(len(te), np.median(ytr))}
    sub = C.df.iloc[tr]
    cs = {t: rc.c_fit(s["magNst"].values, s["magError"].values) for t, s in sub.groupby("magType")}
    c = pd.Series(C.mtype[te]).map(cs).fillna(cs["mb"]).values
    reg["formula"] = c / np.sqrt(np.clip(C.df["magNst"].values[te], 1, None))
    for s in ["S1", "S3"]:
        A, B = C.prep(tr, te, C.SETS[s])
        reg[f"LightGBM {s}"] = LGBMRegressor(n_estimators=500, learning_rate=0.05, max_depth=10, random_state=SEED, verbose=-1).fit(A, ytr).predict(B)
    R["regression"] = {k: {"r2": round(float(r2_score(yts, v)), 4), "mae": round(float(mean_absolute_error(yts, v)), 5),
                           "rmse": round(float(math.sqrt(mean_squared_error(yts, v))), 5),
                           "acc_after_grading": met(yte, rc.label(v), False)["acc"], "f1_after_grading": met(yte, rc.label(v), False)["f1_macro"]}
                       for k, v in reg.items()}
    print("regression", R["regression"], flush=True)
    dump("thr", R)

if "clean" in parts:
    Cc = Ctx(raw, merge_case=True, drop_non_eq=True)
    yc = Cc.y[Cc.te_idx]
    R = {"n": int(len(Cc.df)), "n_train": int(len(Cc.tr_idx)), "n_test": int(len(Cc.te_idx)),
         "magType_columns": len(Cc.SETS["S4"]) - 1, "types": sorted(Cc.df["magType"].unique().tolist())}
    for rn in ["MAJ", "LOOKUP", "FORMULA"]:
        R[rn] = met(yc, Cc.rule(rn, Cc.tr_idx, Cc.te_idx), False)
    for s in ["S1", "S3"]:
        for m in MODELS:
            R[f"{s}|{m}"] = met(yc, Cc.learned(m, Cc.tr_idx, Cc.te_idx, s)[0], False)
            print("clean", s, m, R[f"{s}|{m}"]["acc"], R[f"{s}|{m}"]["f1_macro"], flush=True)
    print("clean rules", {k: (R[k]["acc"], R[k]["f1_macro"]) for k in ["MAJ", "LOOKUP", "FORMULA"]}, R["n"], R["magType_columns"], flush=True)
    dump("clean", R)

if "spatial" in parts:
    edges = [-180.001, -108, -36, 36, 108, 180.001]
    labs = ["180W to 108W", "108W to 36W", "36W to 36E", "36E to 108E", "108E to 180E"]
    sec = pd.cut(C.df["longitude"], edges, labels=False).values
    meths = [("MAJ", None), ("LOOKUP", None), ("LGBM", "S1"), ("LGBM", "S3"), ("RF", "S3")]
    full = {}
    for m, s in meths:
        full[f"{m}|{s}"] = C.rule(m, tr, te) if s is None else C.learned(m, tr, te, s)[0]
    R = {"sectors": []}
    pooled = {k: np.empty(len(te), dtype=int) for k in full}
    pos = {int(i): k for k, i in enumerate(te)}
    for k_, lab in enumerate(labs):
        a = tr[sec[tr] != k_]; b = te[sec[te] == k_]
        sel = sec[te] == k_
        row = {"sector": lab, "n_train": int(len(a)), "n_test": int(len(b)), "held_out": {}, "all_regions": {}}
        for m, s in meths:
            key = f"{m}|{s}"
            p = C.rule(m, a, b) if s is None else C.learned(m, a, b, s)[0]
            pooled[key][sel] = p
            row["held_out"][key] = met(C.y[b], p, False)
            row["all_regions"][key] = met(C.y[b], full[key][sel], False)
        R["sectors"].append(row)
        print("spatial", lab, len(b), {k: (row["held_out"][k]["acc"], row["all_regions"][k]["acc"]) for k in row["held_out"]}, flush=True)
    R["pooled"] = {k: {"held_out": met(yte, pooled[k], False), "all_regions": met(yte, full[k], False)} for k in full}
    print("spatial pooled", {k: (v["held_out"]["acc"], v["held_out"]["f1_macro"], v["all_regions"]["acc"]) for k, v in R["pooled"].items()}, flush=True)
    dump("spatial", R)
