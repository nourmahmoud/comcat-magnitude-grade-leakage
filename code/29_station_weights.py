import sys, os, json
import numpy as np, pandas as pd
from scipy import stats
out = sys.argv[1]
T = pd.read_csv(os.path.join(out, "28_station_magnitudes.csv"))
M = T[(T.magType == "mb") & (T.n_vals == T.magNst)].copy()
Q = [json.load(open(os.path.join(out, "station_mags", i + ".json")))["mags"]["mb"] for i in M.id]
w = [np.array(q["w"]) for q in Q]; v = [np.array(q["vals"]) for q in Q]
M["n_eff"] = [x.sum() ** 2 / (x ** 2).sum() if x.sum() > 0 else np.nan for x in w]
M["frac"] = [float(((x > 0) & (x < 1)).mean()) for x in w]
M["wmean"] = [np.average(a, weights=b) if b.sum() > 0 else np.nan for a, b in zip(v, w)]
print("distinct weights:", sorted(set(np.round(np.concatenate(w), 2)))[:12], "| events without weights:", int(M.n_eff.isna().sum()))
print("share of stations with weight > 0:", (M.n_used / M.magNst).describe().round(3).to_dict())
print("mag equals weighted mean (1 decimal):", round(float(((M.wmean - M.mag).abs() <= 0.0501).mean() * 100), 2), "%")
R = {}
for name, N in [("magNst", M.magNst), ("n_used", M.n_used.where(M.n_used > 0)), ("n_eff", M.n_eff)]:
    ok = N.notna(); x = 1 / np.sqrt(N[ok]); e = M.magError[ok]; c = float((x * e).sum() / (x * x).sum()); d = (e - c * x).abs()
    R[name] = {"n": int(ok.sum()), "c": round(c, 4), "mae": round(float(d.mean()), 5), "within_0.005_pct": round(float((d <= .005).mean() * 100), 2),
               "r2": round(float(1 - ((e - c * x) ** 2).sum() / ((e - e.mean()) ** 2).sum()), 4)}
    print(name, R[name])
k = M.magError * np.sqrt(M.magNst)
for a in ["sd_all", "sd_used", "mag", "magNst", "year"]:
    r = stats.spearmanr(k, M[a], nan_policy="omit"); R["k~" + a] = [round(float(r.correlation), 3), float(r.pvalue)]; print("k vs", a, R["k~" + a])
se = M.sd_all / np.sqrt(M.magNst); g = lambda e: np.where(e <= .1, 0, np.where(e <= .15, 1, 2))
R["se_all"] = {"r2_reported_vs_se": round(float(np.corrcoef(se, M.magError)[0, 1] ** 2), 4), "same_class_pct": round(float((g(se) == g(M.magError)).mean() * 100), 2)}
R["sd_all_ratio_p90_p10"] = round(float(M.sd_all.quantile(.9) / M.sd_all.quantile(.1)), 3); R["k_ratio_p90_p10"] = round(float(k.quantile(.9) / k.quantile(.1)), 3)
R["n"] = len(M); print(R["se_all"], R["sd_all_ratio_p90_p10"], R["k_ratio_p90_p10"])
json.dump(R, open(os.path.join(out, "29_station_weights.json"), "w"), indent=1)
