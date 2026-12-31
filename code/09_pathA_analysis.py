import sys, os, json, time, math, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from scipy import stats
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 42
data_csv, out_dir, part = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
TRAIN_END = pd.Timestamp("2023-01-01", tz="UTC")
TEST_END = pd.Timestamp("2025-12-11", tz="UTC")
NUM = ["latitude", "longitude", "depth", "mag", "nst", "gap", "dmin", "rms", "horizontalError", "depthError", "magNst"]
ENG = ["Station_Coverage", "Rms_Inverse", "Abs_Latitude", "Mag_Station_Density", "Network_Quality",
       "Distance_Ratio", "Hour_sin", "Hour_cos", "Month_sin", "Month_cos"]
MW = ["mww", "mwr", "mwb"]


def label(e):
    return np.where(e <= 0.1, 0, np.where(e <= 0.15, 1, 2))


raw = pd.read_csv(data_csv)
raw["time"] = pd.to_datetime(raw["time"], utc=True, format="ISO8601")
raw = raw[raw["time"] < TEST_END].sort_values("time").reset_index(drop=True)
raw["year"] = raw["time"].dt.year

df = raw.dropna(subset=["magError"]).copy()
df["y"] = label(df["magError"].values)
df = df.dropna(subset=["gap", "dmin", "rms", "horizontalError", "magNst"]).reset_index(drop=True)
nst = df["nst"]
df["Station_Coverage"] = nst / (df["gap"] + 1)
df["Rms_Inverse"] = 1 / (df["rms"] + 0.01)
df["Abs_Latitude"] = df["latitude"].abs()
df["Mag_Station_Density"] = df["mag"] / (nst * df["dmin"] + 1)
df["Network_Quality"] = nst * df["magNst"] / (df["gap"] * df["rms"] + 1)
df["Distance_Ratio"] = df["dmin"] / (df["gap"] + 1)
h, mo = df["time"].dt.hour, df["time"].dt.month
df["Hour_sin"], df["Hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
df["Month_sin"], df["Month_cos"] = np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)
OH = pd.get_dummies(df["magType"], prefix="magType").astype(int)
X = pd.concat([df[NUM + ENG], OH], axis=1)
y = df["y"].values
OHC = list(OH.columns)
SETS = {"S1": NUM + ENG + OHC,
        "S2": [c for c in NUM + ENG if c not in ("magNst", "Network_Quality")],
        "S3": [c for c in NUM + ENG if c not in ("magNst", "Network_Quality", "nst", "Station_Coverage", "Mag_Station_Density")],
        "S4": ["magNst"] + OHC}
tr_idx = np.where((df["time"] < TRAIN_END).values)[0]
te_idx = np.where((df["time"] >= TRAIN_END).values)[0]
cell = (df["magType"].astype(str) + "|" + df["magNst"].astype(int).astype(str)).values
mtype = df["magType"].astype(str).values


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round((c - h) * 100, 2), round((c + h) * 100, 2)]


def met(yt, yp, full=True):
    r = {"acc": accuracy_score(yt, yp) * 100,
         "precision_macro": precision_score(yt, yp, average="macro", zero_division=0) * 100,
         "recall_macro": recall_score(yt, yp, average="macro", zero_division=0) * 100,
         "f1_macro": f1_score(yt, yp, average="macro", zero_division=0) * 100,
         "f1_weighted": f1_score(yt, yp, average="weighted", zero_division=0) * 100}
    if full:
        r["acc_ci95"] = wilson(int((yt == yp).sum()), len(yt))
        r["precision_per_class"] = [round(v * 100, 2) for v in precision_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0)]
        r["recall_per_class"] = [round(v * 100, 2) for v in recall_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0)]
        r["f1_per_class"] = [round(v * 100, 2) for v in f1_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0)]
        r["cm"] = confusion_matrix(yt, yp, labels=[0, 1, 2]).tolist()
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}


def prep(a, b, cols):
    cont = [c for c in cols if c in NUM + ENG]
    A, B = X.iloc[a][cols].copy(), X.iloc[b][cols].copy()
    if cont:
        sc = RobustScaler().fit(A[cont])
        A[cont] = np.nan_to_num(sc.transform(A[cont]), nan=0.0)
        B[cont] = np.nan_to_num(sc.transform(B[cont]), nan=0.0)
    return A.values.astype("float32"), B.values.astype("float32")


def rule(name, a, b):
    ya = y[a]
    if name == "MAJ":
        return np.full(len(b), np.bincount(ya).argmax())
    if name == "LOOKUP":
        tab = pd.Series(ya, index=cell[a]).groupby(level=0).agg(lambda s: s.value_counts().idxmax())
        fb = pd.Series(ya, index=mtype[a]).groupby(level=0).agg(lambda s: s.value_counts().idxmax())
        p = pd.Series(cell[b]).map(tab).fillna(pd.Series(mtype[b]).map(fb)).fillna(0)
        return p.astype(int).values
    if name == "FORMULA":
        sub = df.iloc[a]
        cs = {}
        for t, s in sub.groupby("magType"):
            xx = 1 / np.sqrt(s["magNst"].clip(lower=1).values)
            cs[t] = float(np.sum(xx * s["magError"].values) / np.sum(xx * xx))
        c = pd.Series(mtype[b]).map(cs).fillna(cs.get("mb", 0.557)).values
        est = c / np.sqrt(df.iloc[b]["magNst"].clip(lower=1).values)
        return label(est)
    raise ValueError(name)


def learned(name, a, b, cols, seed=SEED):
    A, B = prep(a, b, cols)
    ya = y[a]
    t0 = time.time()
    if name == "LR":
        m = LogisticRegression(max_iter=1000, C=1.0, penalty="l2", solver="liblinear", class_weight="balanced", random_state=seed).fit(A, ya)
    elif name == "DT":
        m = DecisionTreeClassifier(max_depth=10, min_samples_split=2, class_weight="balanced", random_state=seed).fit(A, ya)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=2, class_weight="balanced", random_state=seed, n_jobs=-1).fit(A, ya)
    elif name == "XGB":
        m = XGBClassifier(n_estimators=100, learning_rate=0.01, max_depth=10, eval_metric="mlogloss", tree_method="gpu_hist",
                          random_state=seed).fit(A, ya, sample_weight=compute_sample_weight("balanced", ya))
    elif name == "LGBM":
        m = LGBMClassifier(n_estimators=100, learning_rate=0.01, max_depth=10, class_weight="balanced", random_state=seed, verbose=-1).fit(A, ya)
    elif name == "DNN":
        import tensorflow as tf
        from tensorflow.keras import layers, regularizers
        tf.keras.utils.set_random_seed(seed)
        inp = layers.Input(shape=(A.shape[1],)); x = inp
        for u in (64, 32, 16):
            x = layers.Dense(u, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x)
            x = layers.BatchNormalization()(x); x = layers.Dropout(0.4)(x)
        m = tf.keras.Model(inp, layers.Dense(3, activation="softmax")(x))
        m.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        cls = np.unique(ya)
        cw = compute_class_weight("balanced", classes=cls, y=ya)
        At, Av, yt, yv = train_test_split(A, ya, test_size=0.2, stratify=ya, random_state=seed)
        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        hist = m.fit(At, yt, validation_data=(Av, yv), epochs=100, batch_size=64, callbacks=[es],
                     class_weight={int(k): float(w) for k, w in zip(cls, cw)}, verbose=0)
        p = m.predict(B, verbose=0).argmax(1)
        return p, time.time() - t0, {"epochs": len(hist.history["loss"]), "params": int(m.count_params())}
    else:
        raise ValueError(name)
    return m.predict(B), time.time() - t0, {}


def pipeline_pca_smote(name, a, b, cols):
    A, B = prep(a, b, cols)
    ss = StandardScaler().fit(A); A, B = ss.transform(A), ss.transform(B)
    pca = PCA(n_components=0.90, random_state=SEED).fit(A)
    A, B = pca.transform(A), pca.transform(B)
    A, ya = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(A, y[a])
    mdl = {"LR": LogisticRegression(max_iter=1000, C=1.0, penalty="l2", solver="liblinear", random_state=SEED),
           "DT": DecisionTreeClassifier(max_depth=10, min_samples_split=2, class_weight="balanced", random_state=SEED),
           "RF": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=2, class_weight="balanced", random_state=SEED, n_jobs=-1),
           "XGB": XGBClassifier(n_estimators=100, learning_rate=0.01, max_depth=10, eval_metric="mlogloss", tree_method="gpu_hist", random_state=SEED),
           "LGBM": LGBMClassifier(n_estimators=100, learning_rate=0.01, max_depth=10, class_weight="balanced", random_state=SEED, verbose=-1)}[name]
    return mdl.fit(A, ya).predict(B), int(pca.n_components_)


MODELS = ["LR", "DT", "RF", "XGB", "LGBM", "DNN"]
R = {}

if part == "data":
    R["n_raw"] = int(len(raw)); R["n_labelled"] = int(raw["magError"].notna().sum()); R["n_clean"] = int(len(df))
    R["n_train"], R["n_test"] = int(len(tr_idx)), int(len(te_idx))
    R["counts_train"] = np.bincount(y[tr_idx], minlength=3).tolist(); R["counts_test"] = np.bincount(y[te_idx], minlength=3).tolist()
    lab = raw.dropna(subset=["magError"]).copy(); lab["y"] = label(lab["magError"].values)
    R["counts_labelled"] = np.bincount(lab["y"], minlength=3).tolist()
    R["share_labelled"] = [round(v * 100, 2) for v in np.bincount(lab["y"], minlength=3) / len(lab)]
    R["counts_clean"] = np.bincount(y, minlength=3).tolist()
    R["type_counts"] = raw["type"].value_counts().to_dict()
    R["missing_pct"] = {c: round(float(raw[c].isna().mean() * 100), 2) for c in raw.columns if c != "year"}
    mt = []
    for t, s in raw.groupby("magType"):
        sl = s.dropna(subset=["magError"]); yy = label(sl["magError"].values)
        mt.append({"magType": t, "n": int(len(s)), "n_magError": int(len(sl)),
                   "high": int((yy == 0).sum()), "medium": int((yy == 1).sum()), "low": int((yy == 2).sum())})
    R["magType_table"] = sorted(mt, key=lambda r: -r["n"])
    by = []
    for yr, s in raw.groupby("year"):
        sl = s.dropna(subset=["magError"]); yy = label(sl["magError"].values)
        sm = sl.dropna(subset=["magNst"])
        by.append({"year": int(yr), "n": int(len(s)), "n_magError": int(len(sl)),
                   "share_high": round(float((yy == 0).mean() * 100), 2), "share_medium": round(float((yy == 1).mean() * 100), 2),
                   "share_low": round(float((yy == 2).mean() * 100), 2),
                   "nst_missing_pct": round(float(s["nst"].isna().mean() * 100), 2),
                   "median_magNst_mb": float(sm.loc[sm["magType"] == "mb", "magNst"].median()),
                   "median_magNst_mww": float(sm.loc[sm["magType"] == "mww", "magNst"].median()),
                   "share_Mw_types": round(float(sl["magType"].isin(MW).mean() * 100), 2),
                   "share_high_mb": round(float((label(sl.loc[sl["magType"] == "mb", "magError"].values) == 0).mean() * 100), 2)})
    R["by_year"] = by
    fl = {}
    lm = lab.dropna(subset=["magNst"])
    for name, types in [("mww", ["mww"]), ("mwr", ["mwr"]), ("mwb", ["mwb"]), ("Mw types", MW), ("mb", ["mb"])]:
        s = lm[lm["magType"].isin(types)]
        N, e = s["magNst"].values, s["magError"].values
        xx = 1 / np.sqrt(np.clip(N, 1, None))
        c = float(np.sum(xx * e) / np.sum(xx * xx))
        yy = label(e)
        t = pd.DataFrame({"N": N, "y": yy})
        pur = t.groupby("N")["y"].agg(lambda v: v.value_counts(normalize=True).iloc[0]); cnt = t.groupby("N").size()
        rho = stats.spearmanr(e, N).correlation
        fl[name] = {"n": int(len(s)), "c_fit": round(c, 4),
                    "share_exact_0.31_3dp": round(float(np.mean(np.isclose(e, np.round(0.31 / np.sqrt(N), 3), atol=5e-4))) * 100, 2),
                    "share_within_0.005_of_fit": round(float(np.mean(np.abs(e - c * xx) <= 0.005)) * 100, 2),
                    "spearman": round(float(rho), 4),
                    "label_purity_given_magNst": round(float((pur * cnt).sum() / cnt.sum()) * 100, 2),
                    "cut_high_magNst_ge": int(math.ceil((c / 0.10) ** 2)), "cut_low_magNst_le": int(math.ceil((c / 0.15) ** 2)) - 1}
    R["formula"] = fl
    s = lm[lm["magType"] == "mb"]
    near = {}
    for N in list(range(11, 17)) + list(range(28, 35)):
        v = label(s.loc[s["magNst"] == N, "magError"].values)
        if len(v):
            near[int(N)] = {"n": int(len(v)), "high": round(float((v == 0).mean() * 100), 1),
                            "medium": round(float((v == 1).mean() * 100), 1), "low": round(float((v == 2).mean() * 100), 1)}
    R["mb_near_cutoffs"] = near
    R["sets"] = {k: v for k, v in SETS.items()}
    R["n_features"] = {k: len(v) for k, v in SETS.items()}
    print(json.dumps({k: v for k, v in R.items() if k not in ("by_year", "magType_table")}, indent=1))
    json.dump(R, open(os.path.join(out_dir, "09_data.json"), "w"), indent=1)

elif part == "temporal":
    for rn in ["MAJ", "LOOKUP", "FORMULA"]:
        R[rn] = met(y[te_idx], rule(rn, tr_idx, te_idx)); print(rn, R[rn]["acc"], R[rn]["f1_macro"], flush=True)
    for s in ["S1", "S2", "S3"]:
        for mname in MODELS:
            p, t, info = learned(mname, tr_idx, te_idx, SETS[s])
            r = met(y[te_idx], p); r["time_s"] = round(t, 1); r.update(info)
            R[f"{s}|{mname}"] = r
            print(s, mname, r["acc"], r["f1_macro"], r["time_s"], flush=True)
    p, t, info = learned("LGBM", tr_idx, te_idx, SETS["S4"])
    R["S4|LGBM"] = met(y[te_idx], p); R["S4|LGBM"]["time_s"] = round(t, 1)
    print("S4 LGBM", R["S4|LGBM"]["acc"], R["S4|LGBM"]["f1_macro"], flush=True)
    for mname in ["LR", "DT", "RF", "XGB", "LGBM"]:
        p, npc = pipeline_pca_smote(mname, tr_idx, te_idx, SETS["S1"])
        r = met(y[te_idx], p); r["pcs"] = npc
        R[f"PCA_SMOTE|{mname}"] = r
        print("PCA_SMOTE", mname, r["acc"], r["f1_macro"], r["f1_weighted"], npc, flush=True)
    json.dump(R, open(os.path.join(out_dir, "09_temporal.json"), "w"), indent=1)

elif part == "seeds":
    for s in ["S1", "S2", "S3"]:
        runs = []
        for sd in [42, 1, 2, 3, 4]:
            p, t, info = learned("DNN", tr_idx, te_idx, SETS[s], seed=sd)
            r = met(y[te_idx], p, full=False); r["seed"] = sd; r.update(info); runs.append(r)
            print(s, sd, r["acc"], r["f1_macro"], info, flush=True)
        a = np.array([r["acc"] for r in runs]); f = np.array([r["f1_macro"] for r in runs])
        R[s] = {"runs": runs, "acc_mean": round(float(a.mean()), 2), "acc_sd": round(float(a.std(ddof=1)), 2),
                "acc_min": round(float(a.min()), 2), "acc_max": round(float(a.max()), 2),
                "f1_macro_mean": round(float(f.mean()), 2), "f1_macro_sd": round(float(f.std(ddof=1)), 2)}
    json.dump(R, open(os.path.join(out_dir, "09_seeds.json"), "w"), indent=1)

elif part == "cv":
    tss = TimeSeriesSplit(n_splits=5)
    folds = [(tr_idx[a], tr_idx[b]) for a, b in tss.split(tr_idx)]
    R["folds"] = [{"n_train": int(len(a)), "n_val": int(len(b)),
                   "val_start": str(df.iloc[b[0]]["time"].date()), "val_end": str(df.iloc[b[-1]]["time"].date()),
                   "nst_missing_train": round(float(df.iloc[a]["nst"].isna().mean() * 100), 1),
                   "nst_missing_val": round(float(df.iloc[b]["nst"].isna().mean() * 100), 1),
                   "val_share_high": round(float((y[b] == 0).mean() * 100), 2)} for a, b in folds]
    jobs = [(rn, None) for rn in ["MAJ", "LOOKUP", "FORMULA"]] + [(m, s) for s in ["S1", "S2", "S3"] for m in MODELS] + [("LGBM", "S4")]
    for mname, s in jobs:
        key = mname if s is None else f"{s}|{mname}"
        res = []
        for a, b in folds:
            p = rule(mname, a, b) if s is None else learned(mname, a, b, SETS[s])[0]
            res.append(met(y[b], p, full=False))
        acc = np.array([r["acc"] for r in res]); f1 = np.array([r["f1_macro"] for r in res])
        R[key] = {"acc": acc.round(2).tolist(), "f1_macro": f1.round(2).tolist(),
                  "acc_mean": round(float(acc.mean()), 2), "acc_sd": round(float(acc.std(ddof=1)), 2),
                  "f1_macro_mean": round(float(f1.mean()), 2), "f1_macro_sd": round(float(f1.std(ddof=1)), 2)}
        print(key, R[key]["acc"], R[key]["acc_mean"], R[key]["f1_macro_mean"], flush=True)
    ratio = float(np.mean([f["n_val"] / f["n_train"] for f in R["folds"]]))
    pairs = [("S1|DNN", "S1|LGBM"), ("S1|DNN", "S1|LR"), ("S1|LGBM", "LOOKUP"), ("S1|LGBM", "S1|XGB"),
             ("S2|DNN", "S2|LGBM"), ("S3|DNN", "S3|LGBM"), ("S3|LGBM", "S3|XGB"), ("S3|LGBM", "S3|RF"),
             ("S3|LGBM", "S2|LGBM"), ("S3|DNN", "S2|DNN")]
    tt = []
    for p1, p2 in pairs:
        d = np.array(R[p1]["acc"]) - np.array(R[p2]["acc"]); k = len(d)
        se = math.sqrt((1 / k + ratio) * d.var(ddof=1))
        t = d.mean() / se if se > 0 else float("nan")
        tt.append({"pair": f"{p1} vs {p2}", "mean_diff": round(float(d.mean()), 2), "t": round(float(t), 3),
                   "p_corrected": round(float(2 * stats.t.sf(abs(t), k - 1)), 4),
                   "p_naive": round(float(stats.ttest_rel(R[p1]["acc"], R[p2]["acc"]).pvalue), 4)})
        print(tt[-1], flush=True)
    R["ttests"] = tt
    json.dump(R, open(os.path.join(out_dir, "09_cv.json"), "w"), indent=1)

elif part == "shap":
    import shap
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(te_idx), size=5000, replace=False)
    for s in ["S1", "S3"]:
        A, B = prep(tr_idx, te_idx, SETS[s])
        m = LGBMClassifier(n_estimators=100, learning_rate=0.01, max_depth=10, class_weight="balanced", random_state=SEED, verbose=-1).fit(A, y[tr_idx])
        sv = shap.TreeExplainer(m).shap_values(B[sample])
        sv = np.stack(sv, axis=0) if isinstance(sv, list) else np.moveaxis(sv, -1, 0)
        per_class = np.abs(sv).mean(axis=1)
        total = per_class.sum(axis=0)
        order = np.argsort(-total)
        R[s] = {"features": [SETS[s][i] for i in order],
                "mean_abs_total": [round(float(total[i]), 5) for i in order],
                "mean_abs_high": [round(float(per_class[0, i]), 5) for i in order],
                "mean_abs_medium": [round(float(per_class[1, i]), 5) for i in order],
                "mean_abs_low": [round(float(per_class[2, i]), 5) for i in order]}
        top = sum(total[i] for i in order[:2]) / total.sum() * 100
        R[s]["share_top2_pct"] = round(float(top), 1)
        print(s, list(zip(R[s]["features"][:8], R[s]["mean_abs_total"][:8])), "top2 share", R[s]["share_top2_pct"], flush=True)
    json.dump(R, open(os.path.join(out_dir, "09_shap.json"), "w"), indent=1)
