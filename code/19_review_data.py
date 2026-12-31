import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score
from lightgbm import LGBMRegressor
import rv_common as rc

csv, out = sys.argv[1], sys.argv[2]
raw = rc.load_raw(csv)
C = rc.Ctx(raw)
df = C.df.copy()
df["tr"] = (df["time"] < rc.TRAIN_END).values
e_all, N_all = df["magError"].values, df["magNst"].values
R = {}
pct = lambda x: round(float(x) * 100, 2)
CLEAN = ["gap", "dmin", "rms", "horizontalError", "magNst"]

lab = raw.dropna(subset=["magError"])
kept = lab.dropna(subset=CLEAN)
rem = lab.drop(kept.index)
R["n_raw"], R["n_labelled"], R["n_clean"] = len(raw), len(lab), len(df)
R["removed"] = {"n": len(rem), "missing_each": {c: int(rem[c].isna().sum()) for c in CLEAN},
                "missing_magNst_only": int((rem["magNst"].isna() & rem[[c for c in CLEAN if c != "magNst"]].notna().all(axis=1)).sum()),
                "by_magType": rem["magType"].value_counts().to_dict(), "by_type": rem["type"].value_counts().to_dict(),
                "by_year": rem["year"].value_counts().sort_index().to_dict(),
                "class_counts": np.bincount(rc.label(rem["magError"].values), minlength=3).tolist()}
R["labelled_without_magNst"] = int(lab["magNst"].isna().sum())
R["labelled_by_group"] = {"mb": int((lab["magType"] == "mb").sum()), "Mw": int(lab["magType"].isin(rc.MW).sum()),
                          "other": int((~lab["magType"].isin(rc.MW + ["mb"])).sum())}
R["clean_by_group"] = {"mb": int((df["magType"] == "mb").sum()), "Mw": int(df["magType"].isin(rc.MW).sum()),
                       "other": int((~df["magType"].isin(rc.MW + ["mb"])).sum()),
                       "other_labels": int(df.loc[~df["magType"].isin(rc.MW + ["mb"]), "magType"].nunique())}
ne = []
for t in sorted(raw["type"].unique()):
    if t == "earthquake":
        continue
    ne.append({"type": t, "raw": int((raw["type"] == t).sum()), "with_magError": int((lab["type"] == t).sum()),
               "clean": int((df["type"] == t).sum())})
R["non_earthquake"] = ne
R["status_clean"] = df["status"].value_counts().to_dict()
R["net_clean"] = df["net"].value_counts().head(5).to_dict()
R["magError_more_than_3_decimals"] = int((np.abs(e_all * 1000 - np.round(e_all * 1000)) > 1e-6).sum())
print("attrition", json.dumps({k: R[k] for k in ["n_raw", "n_labelled", "n_clean", "removed", "labelled_without_magNst",
                                                  "labelled_by_group", "clean_by_group", "non_earthquake"]}, default=str), flush=True)

te = C.te_idx
p_look = C.rule("LOOKUP", C.tr_idx, te)
p_maj = C.rule("MAJ", C.tr_idx, te)
yte = C.y[te]
look_ok = pd.Series(p_look == yte, index=te)

def cut(c):
    return int(math.ceil((c / 0.10) ** 2)), int(math.ceil((c / 0.15) ** 2)) - 1


def fit_stats(s, c, c0=None):
    N, e = s["magNst"].values, s["magError"].values
    res = e - c / np.sqrt(np.clip(N, 1, None))
    out = {"n": int(len(s)), "within_0.005": pct(np.mean(np.abs(res) <= 0.005 + 1e-9)),
           "rmse": round(float(np.sqrt(np.mean(res ** 2))), 5), "mae": round(float(np.mean(np.abs(res))), 5),
           "max_abs": round(float(np.max(np.abs(res))), 4),
           "exact_c": pct(np.mean(np.abs(e - np.round(c / np.sqrt(N), 3)) <= 0.0005 + 1e-9))}
    if c0 is not None:
        out["exact_c0"] = pct(np.mean(np.abs(e - np.round(c0 / np.sqrt(N), 3)) <= 0.0005 + 1e-9))
    return out


groups = [("mb", ["mb"]), ("mww", ["mww"]), ("mwr", ["mwr"]), ("mwb", ["mwb"]), ("Mw types", rc.MW)]
F = {}
for name, types in groups:
    s = df[df["magType"].isin(types)]
    st, ss = s[s["tr"]], s[~s["tr"]]
    c_tr = rc.c_fit(st["magNst"].values, st["magError"].values)
    c_te = rc.c_fit(ss["magNst"].values, ss["magError"].values)
    c0 = 0.31 if name != "mb" else None
    yy = s["y"].values
    t = pd.DataFrame({"N": s["magNst"].values, "y": yy})
    pur = t.groupby("N")["y"].agg(lambda v: v.value_counts(normalize=True).iloc[0]); cnt = t.groupby("N").size()
    by_year = {int(yr): round(rc.c_fit(g["magNst"].values, g["magError"].values), 4) for yr, g in s.groupby("year")}
    F[name] = {"n": int(len(s)), "n_train": int(len(st)), "n_test": int(len(ss)),
               "high": int((yy == 0).sum()), "medium": int((yy == 1).sum()), "low": int((yy == 2).sum()),
               "c_train": round(c_tr, 4), "c_test": round(c_te, 4), "c_by_year": by_year,
               "c_year_min": min(by_year.values()), "c_year_max": max(by_year.values()),
               "all": fit_stats(s, c_tr, c0), "train": fit_stats(st, c_tr, c0), "test": fit_stats(ss, c_tr, c0),
               "spearman": round(float(stats.spearmanr(s["magError"], s["magNst"]).correlation), 4),
               "fixed_by_magNst": pct((pur * cnt).sum() / cnt.sum()),
               "lookup_test_acc": pct(look_ok.loc[ss.index].mean()) if len(ss) else None,
               "cut_high_ge": cut(c_tr)[0], "cut_low_le": cut(c_tr)[1]}
    print(name, json.dumps({k: v for k, v in F[name].items() if k != "c_by_year"}), flush=True)
R["formula_clean"] = F

mb = df[df["magType"] == "mb"]
near = {}
for N in list(range(11, 17)) + list(range(28, 35)):
    v = mb.loc[mb["magNst"] == N, "y"].values
    if len(v):
        near[int(N)] = {"n": int(len(v)), "high": round(float((v == 0).mean() * 100), 1),
                        "medium": round(float((v == 1).mean() * 100), 1), "low": round(float((v == 2).mean() * 100), 1)}
R["mb_near_cutoffs_clean"] = near
R["mb_magNst_11_12"] = {"n": int(mb["magNst"].isin([11, 12]).sum()), "low_share": pct((mb.loc[mb["magNst"].isin([11, 12]), "y"] == 2).mean())}

df["k"] = df["magError"] * np.sqrt(df["magNst"])
qs = [1, 5, 10, 25, 50, 75, 90, 95, 99]
R["k_percentiles"] = {g: {str(q): round(float(np.percentile(df.loc[df["magType"].isin(t), "k"], q)), 4) for q in qs}
                      for g, t in [("mb", ["mb"]), ("mww", ["mww"]), ("mwr", ["mwr"]), ("mwb", ["mwb"])]}
c_mb = F["mb"]["c_train"]
mb = df[df["magType"] == "mb"].copy()
mb["res"] = mb["magError"] - c_mb / np.sqrt(mb["magNst"])
mb["sector"] = pd.cut(mb["longitude"], [-180.001, -108, -36, 36, 108, 180.001], labels=["180W-108W", "108W-36W", "36W-36E", "36E-108E", "108E-180E"])
mb["magbin"] = pd.cut(mb["mag"], [0, 4.95, 5.45, 10], labels=["4.5-4.9", "5.0-5.4", "5.5+"])
mb["depthbin"] = pd.cut(mb["depth"], [-10, 70, 300, 1000], labels=["<70 km", "70-300 km", ">300 km"])
src = mb["magSource"].where(mb["magSource"].isin(mb["magSource"].value_counts().index[:3]), "other")
mb["src"] = src


def strata(col):
    out = []
    for g, s in mb.groupby(col, observed=True):
        out.append({"stratum": str(g), "n": int(len(s)), "k_median": round(float(s["k"].median()), 4),
                    "k_p25": round(float(s["k"].quantile(0.25)), 4), "k_p75": round(float(s["k"].quantile(0.75)), 4),
                    "c_fit": round(rc.c_fit(s["magNst"].values, s["magError"].values), 4),
                    "within_0.005": pct((s["res"].abs() <= 0.005 + 1e-9).mean()),
                    "fixed_by_magNst_global": None})
    return out


R["mb_strata"] = {c: strata(c) for c in ["src", "year", "magbin", "depthbin", "sector"]}
for c in R["mb_strata"]:
    print("mb by", c, [(r["stratum"], r["n"], r["k_median"], r["c_fit"], r["within_0.005"]) for r in R["mb_strata"][c]], flush=True)
feat = ["latitude", "longitude", "depth", "mag", "gap", "dmin", "rms", "horizontalError", "depthError", "magNst"]
mtr, mte = mb[mb["tr"]], mb[~mb["tr"]]
reg = {}
for nm, cols in [("magNst only", ["magNst"]), ("all fields", feat)]:
    m = LGBMRegressor(n_estimators=500, learning_rate=0.05, max_depth=10, random_state=rc.SEED, verbose=-1).fit(mtr[cols], mtr["res"])
    reg[nm] = {"r2_test": round(float(r2_score(mte["res"], m.predict(mte[cols]))), 4),
               "r2_train": round(float(r2_score(mtr["res"], m.predict(mtr[cols]))), 4)}
reg["residual_sd_test"] = round(float(mte["res"].std()), 5)
reg["spearman_train"] = {c: round(float(stats.spearmanr(mtr["res"], mtr[c], nan_policy="omit").correlation), 3) for c in feat + ["year"]}
R["mb_residual_regression"] = reg
print("mb residual", json.dumps(reg), flush=True)

oth = []
for t, s in df[~df["magType"].isin(rc.MW + ["mb"])].groupby("magType"):
    st, ss = s[s["tr"]], s[~s["tr"]]
    c = rc.c_fit(st["magNst"].values, st["magError"].values) if len(st) >= 5 else None
    k = s["k"]
    oth.append({"magType": t, "n": int(len(s)), "n_train": int(len(st)), "n_test": int(len(ss)),
                "high": int((s["y"] == 0).sum()), "medium": int((s["y"] == 1).sum()), "low": int((s["y"] == 2).sum()),
                "c_train": None if c is None else round(c, 4),
                "within_0.005_train_c": None if c is None else pct(np.mean(np.abs(s["magError"] - c / np.sqrt(s["magNst"])) <= 0.005 + 1e-9)),
                "k_median": round(float(k.median()), 4), "k_iqr": [round(float(k.quantile(0.25)), 4), round(float(k.quantile(0.75)), 4)],
                "magError_unique": int(s["magError"].nunique()),
                "lookup_test_acc": pct(look_ok.loc[ss.index].mean()) if len(ss) else None})
R["other_types"] = sorted(oth, key=lambda r: -r["n"])
for r in R["other_types"]:
    print("other", r, flush=True)

trd = df[df["tr"]]
R["spearman_S3_with_magNst_train"] = {c: round(float(stats.spearmanr(trd[c], trd["magNst"], nan_policy="omit").correlation), 3)
                                      for c in C.SETS["S3"]}
R["spearman_S3_with_magNst_train_mb"] = {c: round(float(stats.spearmanr(trd.loc[trd["magType"] == "mb", c],
                                                                        trd.loc[trd["magType"] == "mb", "magNst"], nan_policy="omit").correlation), 3)
                                         for c in C.SETS["S3"]}
print("spearman S3 vs magNst (train)", R["spearman_S3_with_magNst_train"], flush=True)
yrs = df.loc[te, "year"].values
R["rules_by_test_year"] = {int(yr): {"n": int((yrs == yr).sum()), "share_high": pct((yte[yrs == yr] == 0).mean()),
                                     "lookup_acc": pct((p_look[yrs == yr] == yte[yrs == yr]).mean()),
                                     "always_high_acc": pct((p_maj[yrs == yr] == yte[yrs == yr]).mean())} for yr in sorted(set(yrs))}
print("rules by test year", R["rules_by_test_year"], flush=True)
R["share_high_by_year_clean"] = {int(yr): pct((g["y"] == 0).mean()) for yr, g in df.groupby("year")}
fo = C.folds()
R["folds"] = [{"n_train": int(len(a)), "n_val": int(len(b))} for a, b in fo]
R["fold_remainder"] = int(len(C.tr_idx) - 6 * (len(C.tr_idx) // 6))
json.dump(R, open(os.path.join(out, "19_review_data.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("saved", flush=True)
