import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import rv_common as rc
from rv_common import Ctx, MW
csv, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
C = Ctx(rc.load_raw(csv)); d = C.df; R = {}
c0 = {**{t: 0.31 for t in MW}, "mb": 0.557}
sub = d[d.magType.isin(c0)].copy()
sub["est"] = sub.magType.map(c0) / np.sqrt(sub.magNst)
mw = sub[sub.magType.isin(MW)]
bad = mw[(mw.magError - mw.est.round(3)).abs() > 0.0011]
cols = ["id", "time", "place", "magType", "mag", "magError", "magNst", "est", "net", "magSource", "locationSource"]
print("Mw events off the formula by > 0.0011:", len(bad)); print(bad[cols].to_string())
print("exact share:", ((mw.magError - mw.est.round(3)).abs() < 1e-9).mean(), ((mw.magError - mw.est.round(3)).abs() < 1.01e-3).mean())
R["mw_outliers"] = [{k: str(v) for k, v in r.items()} for r in bad[cols].to_dict("records")]


def r2(e, p): return float(1 - ((e - p) ** 2).sum() / ((e - e.mean()) ** 2).sum())


R["fit"] = {}
for name, s in [("mb", sub[sub.magType == "mb"]), ("mww", sub[sub.magType == "mww"]), ("mwr", sub[sub.magType == "mwr"]),
                ("mwb", sub[sub.magType == "mwb"]), ("Mw", mw), ("Mw without the outliers", mw.drop(bad.index))]:
    for per, q in [("all", s), ("test", s[s.year >= 2023])]:
        if len(q) < 2: continue
        rel = (q.magError - q.est).abs() / q.magError
        R["fit"][f"{name}|{per}"] = {"n": len(q), "r2_fixed_constant": round(r2(q.magError, q.est), 4),
                                     "within_0.005": round(float(((q.magError - q.est).abs() <= 0.005).mean() * 100), 2),
                                     "within_5pct": round(float((rel <= 0.05).mean() * 100), 2),
                                     "within_10pct": round(float((rel <= 0.10).mean() * 100), 2)}
        print(name, per, R["fit"][f"{name}|{per}"])
for t in ["mb", "mww", "mwr", "mwb"]:
    print(t, d[d.magType == t].magSource.value_counts().head(6).to_dict())
R["magSource"] = {t: d[d.magType == t].magSource.value_counts().head(8).to_dict() for t in ["mb", "mww", "mwr", "mwb"]}
n = 34; dense = [n * 64 + 64, 64 * 32 + 32, 32 * 16 + 16, 16 * 3 + 3]; bn = [4 * 64, 4 * 32, 4 * 16]
print("params", dense, bn, sum(dense) + sum(bn), "non trainable", 2 * (64 + 32 + 16))
R["params"] = {"dense": dense, "bn": bn, "total": sum(dense) + sum(bn)}
json.dump(R, open(os.path.join(out, "26_data.json"), "w"), indent=1, default=str)
