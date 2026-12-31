import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rv_common as rc
from rv_common import Ctx, met, SEED, MODELS
from scipy import stats
from sklearn.metrics import f1_score, matthews_corrcoef, balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

csv, out, parts = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
REV1 = os.path.join(os.path.dirname(out.rstrip("\\/")), "review")
raw = rc.load_raw(csv); C = Ctx(raw); tr, te = C.tr_idx, C.te_idx; yte = C.y[te]; ytr = C.y[tr]
dump = lambda n, R: (json.dump(R, open(os.path.join(out, f"27_{n}.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), print("saved", n, flush=True))


def M(yt, yp):
    r = met(yt, yp); r["mcc"] = round(float(matthews_corrcoef(yt, yp)) * 100, 2); r["bal_acc"] = r["recall_macro"]; return r


def lookup_weighted(ctx, a, b):
    ya = ctx.y[a]; w = len(ya) / (3 * np.bincount(ya, minlength=3))
    def tab(keys):
        t = pd.crosstab(pd.Series(keys), pd.Series(ya)).reindex(columns=[0, 1, 2], fill_value=0)
        return pd.Series((t.values * w).argmax(1), index=t.index)
    p = pd.Series(ctx.cell[b]).map(tab(ctx.cell[a])).fillna(pd.Series(ctx.mtype[b]).map(tab(ctx.mtype[a]))).fillna(0)
    return p.astype(int).values


if "tune" in parts:
    import lightgbm as lgb
    old = json.load(open(os.path.join(REV1, "20_tune.json")))
    k = int(round(len(tr) * 0.8)); fit_i, val_i = tr[:k], tr[k:]
    GRID = {"LR": [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]],
            "DT": [{"max_depth": d} for d in [5, 10, 15, 20, None]],
            "RF": [{"max_depth": d, "min_samples_leaf": l} for d in [10, 20, None] for l in [1, 5]],
            "XGB": [{}] + [{"learning_rate": lr, "max_depth": d} for lr in [0.03, 0.1] for d in [4, 6, 10]],
            "LGBM": [{}] + [{"learning_rate": lr, "max_depth": d, "num_leaves": 15 if d == 4 else 31} for lr in [0.03, 0.1] for d in [4, 6, 10]],
            "DNN": [{"units": u, "dropout": dr} for u in [(64, 32, 16), (256, 128, 64)] for dr in [0.4, 0.2]]}
    R, P = {}, {}
    for s in ["S1", "S2", "S3", "S4"]:
        Af, Av = C.prep(fit_i, val_i, C.SETS[s]); yf, yv = C.y[fit_i], C.y[val_i]
        A, Bt = C.prep(tr, te, C.SETS[s])
        for m in MODELS:
            t0 = time.time(); key = f"{s}|{m}"
            if key in old:
                hp, cand = dict(old[key]["chosen"]), old[key]["candidates"]
            else:
                cand = []
                for g in GRID[m]:
                    hp = dict(g)
                    if m == "DNN":
                        _, info = rc.dnn_temporal(A, ytr, A[:1], SEED, refit=False, **hp)
                        cand.append({"hp": hp, "val_f1": info["val_f1_macro"]}); continue
                    if m in ("XGB", "LGBM") and hp:
                        hp["n_estimators"] = 2000
                        mdl = rc.make_model(m, SEED, True, dict(hp, esr=50) if m == "XGB" else hp)
                        wv = compute_sample_weight("balanced", yv)
                        if m == "XGB":
                            mdl.fit(Af, yf, sample_weight=compute_sample_weight("balanced", yf), eval_set=[(Av, yv)], sample_weight_eval_set=[wv], verbose=False)
                            hp["n_estimators"] = int(mdl.best_iteration) + 1
                        else:
                            mdl.fit(Af, yf, eval_set=[(Av, yv)], eval_sample_weight=[wv], eval_metric="multi_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])
                            hp["n_estimators"] = int(mdl.best_iteration_)
                        pv = np.asarray(mdl.predict(Av)).astype(int).ravel()
                    else:
                        pv = rc.fit_predict(m, Af, yf, Av, SEED, True, hp)[0]
                    cand.append({"hp": hp, "val_f1": round(f1_score(yv, pv, average="macro") * 100, 2)})
                hp = dict(max(cand, key=lambda c: c["val_f1"])["hp"])
            hpp = {a: (tuple(v) if isinstance(v, list) else v) for a, v in hp.items()}
            P[key] = rc.dnn_temporal(A, ytr, Bt, SEED, refit=True, **hpp)[0] if m == "DNN" else rc.fit_predict(m, A, ytr, Bt, SEED, True, hpp)[0]
            R[key] = {"chosen": hp, "candidates": cand, "test": M(yte, P[key])}
            if key in old: R[key]["old_acc"] = old[key]["test"]["acc"]
            print("tune", key, hp, R[key]["test"]["acc"], R[key]["test"]["f1_macro"], R[key].get("old_acc"), round(time.time() - t0, 1), "s", flush=True)
    np.savez_compressed(os.path.join(out, "27_tuned_pred.npz"), y=yte, **{a.replace("|", "__"): v for a, v in P.items()})
    dump("tune", R)

if "weight" in parts:
    R, P = {}, {}
    P["LOOKUP|plain"], P["LOOKUP|weighted"] = C.rule("LOOKUP", tr, te), lookup_weighted(C, tr, te)
    tuned = json.load(open(os.path.join(out, "27_tune.json")))
    for s in ["S1", "S4"]:
        for m in MODELS:
            for cw in [True, False]:
                P[f"{s}|{m}|default|{'weighted' if cw else 'plain'}"] = C.learned(m, tr, te, s, cw=cw)[0]
            if m != "DNN":
                hp = tuned[f"{s}|{m}"]["chosen"]
                P[f"{s}|{m}|tuned|weighted"] = C.learned(m, tr, te, s, hp=hp)[0]
                P[f"{s}|{m}|tuned|plain"] = C.learned(m, tr, te, s, cw=False, hp=hp)[0]
    for a, v in P.items():
        R[a] = M(yte, v); print("weight", a, R[a]["acc"], R[a]["f1_macro"], R[a]["bal_acc"], R[a]["mcc"], flush=True)
    np.savez_compressed(os.path.join(out, "27_weight_pred.npz"), y=yte, **{a.replace("|", "__"): v for a, v in P.items()})
    dump("weight", R)

if "pca" in parts:
    R = {}
    A, B = C.prep(tr, te, C.SETS["S1"]); ss = StandardScaler().fit(A); Az, Bz = ss.transform(A), ss.transform(B)
    pca = PCA(n_components=0.90, random_state=SEED).fit(Az)
    for pn, (X, Z) in {"noPCA": (Az, Bz), "PCA": (pca.transform(Az), pca.transform(Bz))}.items():
        Xs, ys = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(X, ytr)
        for m in MODELS:
            for bal in ["none", "weights", "smote"]:
                if m == "DNN": p = rc.dnn_random(X, ytr, Z, SEED, cw=bal == "weights", smote=bal == "smote")[0]
                elif bal == "smote": p = rc.fit_predict(m, Xs, ys, Z, SEED, False)[0]
                else: p = rc.fit_predict(m, X, ytr, Z, SEED, bal == "weights")[0]
                R[f"{pn}|{bal}|{m}"] = M(yte, p); print("pca", pn, bal, m, R[f"{pn}|{bal}|{m}"]["acc"], R[f"{pn}|{bal}|{m}"]["f1_macro"], flush=True)
    dump("pca", R)

if "thr" in parts:
    R = {}
    e_tr = C.df["magError"].values[tr]
    q = [round(float(v), 3) for v in np.quantile(e_tr, [1 / 3, 2 / 3])]
    pairs = [(round(lo, 3), round(hi, 3)) for lo in [0.06, 0.08, 0.10, 0.12, 0.14] for hi in [0.12, 0.15, 0.18, 0.20, 0.25] if hi > lo] + [tuple(q)]
    for lo, hi in pairs:
        Ct = Ctx(raw, lo, hi); yt = Ct.y[Ct.te_idx]
        r = {"shares": [round(float((yt == j).mean() * 100), 2) for j in range(3)]}
        for rn in ["MAJ", "LOOKUP", "FORMULA"]: r[rn] = M(yt, Ct.rule(rn, Ct.tr_idx, Ct.te_idx))
        for s in ["S1", "S3"]: r[f"{s}|LGBM"] = M(yt, Ct.learned("LGBM", Ct.tr_idx, Ct.te_idx, s)[0])
        R[f"{lo}/{hi}"] = r; print("thr", lo, hi, r["shares"], {a: (v["acc"], v["f1_macro"]) for a, v in r.items() if a != "shares"}, flush=True)
    R["terciles"] = q; dump("thr", R)

if "boot" in parts:
    old = np.load(os.path.join(REV1, "20_pred.npz")); tn = np.load(os.path.join(out, "27_tuned_pred.npz")); wn = np.load(os.path.join(out, "27_weight_pred.npz"))
    assert (old["y"] == yte).all()
    P = {a: old[a] for a in old.files if a not in ("y", "te")}
    P.update({"T_" + a: tn[a] for a in tn.files if a != "y"}); P.update({"W_" + a: wn[a] for a in wn.files if a != "y"})
    R = {"metrics": {a: M(yte, v) for a, v in P.items()}, "blocks": {}}
    pairs = [("S1__LGBM", "LOOKUP"), ("T_S1__XGB", "LOOKUP"), ("T_S1__LGBM", "LOOKUP"), ("T_S1__RF", "LOOKUP"), ("T_S1__DT", "LOOKUP"),
             ("T_S1__XGB", "T_S4__XGB"), ("S1__LGBM", "S4__LGBM"), ("S4__LGBM", "LOOKUP"), ("W_S4__LGBM__default__weighted", "W_LOOKUP__weighted"),
             ("W_S1__LGBM__default__weighted", "W_LOOKUP__weighted"), ("W_S4__LGBM__default__plain", "LOOKUP"), ("W_S1__LGBM__default__plain", "LOOKUP"),
             ("W_S1__XGB__tuned__plain", "LOOKUP"), ("LOOKUP", "FORMULA"), ("S1__DNN", "S1__LGBM"), ("T_S1__DNN", "T_S1__XGB"), ("T_S3__RF", "MAJ")]
    days = (C.df["time"].iloc[te] - rc.TRAIN_END).dt.days.values
    def f1acc(cm):
        tp = np.diagonal(cm, axis1=-2, axis2=-1); d = cm.sum(-2) + cm.sum(-1)
        return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0).mean(-1) * 100, tp.sum(-1) / cm.sum((-2, -1)) * 100
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 2), round(float(np.percentile(a, 97.5)), 2)]
    for L in [7, 30, 91]:
        g = days // L; W = int(g.max()) + 1; idx = np.random.default_rng(SEED).integers(0, W, size=(2000, W)); D = {}
        for a, v in P.items():
            cm = np.zeros((W, 3, 3)); np.add.at(cm, (g, yte, v), 1); D[a] = f1acc(cm[idx].sum(1))
        R["blocks"][L] = {"n_blocks": W, "ci": {a: {"acc": ci(v[1]), "f1": ci(v[0])} for a, v in D.items()}, "pairs": {}}
        for a, b in pairs:
            R["blocks"][L]["pairs"][f"{a} vs {b}"] = {"acc_diff": round(float(((P[a] == yte).mean() - (P[b] == yte).mean()) * 100), 2),
                "f1_diff": round(float(f1_score(yte, P[a], average="macro") * 100 - f1_score(yte, P[b], average="macro") * 100), 2),
                "acc_ci": ci(D[a][1] - D[b][1]), "f1_ci": ci(D[a][0] - D[b][0])}
            print("boot", L, a, b, R["blocks"][L]["pairs"][f"{a} vs {b}"], flush=True)
    mc = {}
    for a, b in pairs:
        c1, c2 = P[a] == yte, P[b] == yte; n1, n2 = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
        mc[f"{a} vs {b}"] = [n1, n2, float(stats.binomtest(min(n1, n2), n1 + n2, 0.5).pvalue) if n1 + n2 else 1.0]
    R["mcnemar"] = mc; dump("boot", R)
