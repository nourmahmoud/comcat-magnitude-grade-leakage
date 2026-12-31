import sys, os, json
import numpy as np
import pandas as pd

src_dir, res_dir = sys.argv[1], sys.argv[2]
os.makedirs(res_dir, exist_ok=True)
out = {}

files = sorted(f for f in os.listdir(src_dir) if f.startswith("usgs_M4.5_") and f.endswith(".csv"))
df = pd.concat([pd.read_csv(os.path.join(src_dir, f)) for f in files], ignore_index=True)
df = df.drop_duplicates("id")
df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
df["updated"] = pd.to_datetime(df["updated"], utc=True, format="ISO8601")
df = df.sort_values("time").reset_index(drop=True)
df.to_csv(os.path.join(res_dir, "usgs_M4.5_2015-2025_merged.csv"), index=False)

out["n_rows"] = int(len(df))
out["n_columns"] = int(df.shape[1])
out["time_min"] = str(df["time"].min()); out["time_max"] = str(df["time"].max())
out["type_counts"] = df["type"].value_counts().to_dict()
out["status_counts"] = df["status"].value_counts().to_dict()
out["magType_counts"] = df["magType"].value_counts().to_dict()
out["missing_fraction"] = {c: round(float(df[c].isna().mean()), 4) for c in df.columns}

def label(me):
    return np.where(me <= 0.1, 0, np.where(me <= 0.15, 1, 2))

lab = df.dropna(subset=["magError"]).copy()
lab["y"] = label(lab["magError"].values)
vc = lab["y"].value_counts(normalize=True).sort_index()
out["class_share_all_with_magError"] = {int(k): round(float(v) * 100, 2) for k, v in vc.items()}
out["n_with_magError"] = int(len(lab))

test = lab[(lab["time"] >= "2023-01-01") & (lab["time"] < "2025-12-11")]
out["test_2023_2025_n"] = int(len(test))
out["test_2023_2025_counts"] = {int(k): int(v) for k, v in test["y"].value_counts().sort_index().items()}
out["test_2023_2025_share_high"] = round(float((test["y"] == 0).mean() * 100), 2)
test10 = lab[(lab["time"] >= "2023-01-01") & (lab["time"] < "2025-12-10")]
out["test_2023_to_2025-12-09_n"] = int(len(test10))
out["test_2023_to_2025-12-09_counts"] = {int(k): int(v) for k, v in test10["y"].value_counts().sort_index().items()}
train = lab[lab["time"] < "2023-01-01"]
out["train_2015_2022_n"] = int(len(train))
out["train_2015_2022_counts"] = {int(k): int(v) for k, v in train["y"].value_counts().sort_index().items()}

df["year"] = df["time"].dt.year
out["magError_missing_by_year"] = df.groupby("year")["magError"].apply(lambda s: round(float(s.isna().mean()), 4)).to_dict()
out["magError_missing_by_magType"] = df.groupby("magType")["magError"].apply(lambda s: f"{s.isna().mean():.3f} of {len(s)}").to_dict()
out["nst_missing_by_year"] = df.groupby("year")["nst"].apply(lambda s: round(float(s.isna().mean()), 4)).to_dict()

lab["year"] = lab["time"].dt.year
out["share_high_by_year"] = lab.groupby("year")["y"].apply(lambda s: round(float((s == 0).mean() * 100), 1)).to_dict()
out["share_low_by_year"] = lab.groupby("year")["y"].apply(lambda s: round(float((s == 2).mean() * 100), 1)).to_dict()
out["status_reviewed_by_year"] = df.groupby("year")["status"].apply(lambda s: round(float((s == "reviewed").mean() * 100), 1)).to_dict()

tab = pd.crosstab(lab["magType"], lab["y"])
tab["n"] = tab.sum(axis=1)
out["label_by_magType"] = {mt: {"n": int(r["n"]), "high": int(r.get(0, 0)), "med": int(r.get(1, 0)), "low": int(r.get(2, 0))}
                           for mt, r in tab.sort_values("n", ascending=False).iterrows()}

k = lab.dropna(subset=["magNst"]).copy()
k["cell"] = k["magType"].astype(str) + "|" + k["magNst"].astype(int).astype(str)
mode_all = k.groupby("cell")["y"].agg(lambda s: s.value_counts().idxmax())
out["lookup_magType_magNst_insample_acc"] = round(float((k["cell"].map(mode_all) == k["y"]).mean() * 100), 2)
ktr, kte = k[k["time"] < "2023-01-01"], k[(k["time"] >= "2023-01-01")]
mode_tr = ktr.groupby("cell")["y"].agg(lambda s: s.value_counts().idxmax())
pred = kte["cell"].map(mode_tr)
cov = pred.notna()
fallback = kte["magType"].map(ktr.groupby("magType")["y"].agg(lambda s: s.value_counts().idxmax())).fillna(0)
pred_full = pred.fillna(fallback)
out["lookup_magType_magNst_out_of_time_acc"] = round(float((pred_full == kte["y"]).mean() * 100), 2)
out["lookup_cells_seen_share"] = round(float(cov.mean() * 100), 2)
from sklearn.metrics import f1_score
out["lookup_out_of_time_macroF1"] = round(float(f1_score(kte["y"], pred_full.astype(int), average="macro") * 100), 2)

det = {}
for mt in ["mb", "mww", "mwr", "mwb", "mwc", "ml", "mb_lg", "mw", "md", "ms_20", "mwp", "ms"]:
    s = lab[(lab["magType"] == mt)].dropna(subset=["magNst"])
    if len(s) < 50:
        continue
    g = s.groupby("magNst")["magError"]
    share_mode = float((s["magError"] == s["magNst"].map(g.agg(lambda v: v.round(4).mode().iloc[0]))).mean())
    x = 1 / np.sqrt(s["magNst"].clip(lower=1).values)
    c = float(np.sum(x * s["magError"].values) / np.sum(x * x))
    resid = s["magError"].values - c * x
    r2 = 1 - np.sum(resid ** 2) / np.sum((s["magError"].values - s["magError"].mean()) ** 2)
    rho = s[["magError", "magNst"]].corr(method="spearman").iloc[0, 1]
    det[mt] = {"n": int(len(s)), "spearman_magError_magNst": round(float(rho), 3),
               "share_equal_to_modal_value_given_magNst": round(share_mode, 3),
               "fit_c_over_sqrt_magNst": {"c": round(c, 4), "R2": round(float(r2), 3)},
               "n_unique_magError": int(s["magError"].round(4).nunique())}
out["magError_vs_magNst"] = det

snap = pd.Timestamp("2025-12-10", tz="UTC")
out["updated_after_2025-12-10_by_year"] = df.groupby("year")["updated"].apply(lambda s: int((s > snap).sum())).to_dict()

with open(os.path.join(res_dir, "01_audit.json"), "w") as f:
    json.dump(out, f, indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
