import sys, os, json, time, urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd
import rv_common as rc
csv, out = sys.argv[1], sys.argv[2]
n_mb, n_mw = int(sys.argv[3]) if len(sys.argv) > 3 else 400, int(sys.argv[4]) if len(sys.argv) > 4 else 30
cache = os.path.join(out, "station_mags"); os.makedirs(cache, exist_ok=True)
d = rc.Ctx(rc.load_raw(csv)).df
S = pd.concat([d[d.magType == "mb"].sample(n_mb, random_state=42)] + [d[d.magType == t].sample(n_mw, random_state=42) for t in ["mww", "mwr", "mwb"]])


def get(u):
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=60) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 409, 410): return None
            time.sleep(3 * (k + 1))
        except Exception: time.sleep(3 * (k + 1))
    return None


def fetch(i):
    f = os.path.join(cache, i + ".json")
    if os.path.exists(f): return json.load(open(f))
    r = {"id": i, "mags": {}}
    g = get(f"https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={i}&format=geojson"); time.sleep(0.15)
    if g:
        pr = json.loads(g)["properties"]["products"].get("phase-data", [])
        pr = [p for p in pr if p["source"] == "us"] or pr
        u = [v["url"] for k, v in pr[0]["contents"].items() if k.endswith("quakeml.xml")] if pr else []
        x = get(u[0]) if u else None; time.sleep(0.15)
        if x:
            root = ET.fromstring(x); tag = lambda e: e.tag.split("}")[-1]
            sm = {}
            for e in root.iter():
                if tag(e) == "stationMagnitude":
                    v = [c for m in e if tag(m) == "mag" for c in m if tag(c) == "value"]
                    sm[e.get("publicID")] = float(v[0].text)
            for e in root.iter():
                if tag(e) != "magnitude": continue
                t = [c.text for c in e if tag(c) == "type"][0]; q = {"type": t, "vals": [], "w": []}
                for c in e:
                    if tag(c) == "mag":
                        for z in c: q[tag(z)] = float(z.text)
                    if tag(c) == "stationCount": q["n"] = int(c.text)
                    if tag(c) == "stationMagnitudeContribution":
                        s = {tag(z): z.text for z in c}
                        if s.get("stationMagnitudeID") in sm:
                            q["vals"].append(sm[s["stationMagnitudeID"]]); q["w"].append(float(s.get("weight", 1)))
                r["mags"][t] = q
    json.dump(r, open(f, "w")); return r


from concurrent.futures import ThreadPoolExecutor


def safe(i):
    try: return i, fetch(i)
    except Exception as ex: print("skip", i, ex, flush=True); return i, {"mags": {}}


rows, t0 = [], time.time()
with ThreadPoolExecutor(6) as ex: GOT = dict(ex.map(safe, S["id"]))
print("fetched", len(GOT), round(time.time() - t0), "s", flush=True)
for k, (_, e) in enumerate(S.iterrows()):
    try: q = GOT[e["id"]]["mags"].get(e.magType)
    except Exception as ex: print("skip", e["id"], ex); q = None
    v = np.array(q["vals"]) if q else np.array([]); w = np.array(q["w"]) if q else np.array([])
    u = v[w > 0] if len(v) else v
    rows.append({"id": e["id"], "year": e.year, "magType": e.magType, "mag": e.mag, "magError": e.magError, "magNst": e.magNst,
                 "found": q is not None, "n_vals": len(v), "n_used": len(u), "sd_all": v.std(ddof=1) if len(v) > 1 else np.nan,
                 "sd_used": u.std(ddof=1) if len(u) > 1 else np.nan, "phase_err": q.get("uncertainty") if q else np.nan})
    if k % 50 == 0: print(k, round(time.time() - t0), "s", flush=True)
T = pd.DataFrame(rows); T.to_csv(os.path.join(out, "28_station_magnitudes.csv"), index=False)
print(T.groupby("magType")[["found", "n_vals", "n_used"]].describe().T.to_string())
M = T[(T.magType == "mb") & (T.n_vals == T.magNst) & (T.magNst >= 3)].copy(); R = {"n_sampled": n_mb, "n_with_full_station_list": len(M)}
rt = np.sqrt(M.magNst)
cand = {"sd_all/sqrt(N)": M.sd_all / rt, "sd_used/sqrt(N)": M.sd_used / rt, "sd_used/sqrt(n_used)": M.sd_used / np.sqrt(M.n_used), "0.557/sqrt(N)": 0.557 / rt}
for k, p in cand.items():
    a = (M.magError - p).abs(); R[k] = {"mae": round(float(a.mean()), 5), "within_0.005_pct": round(float((a <= 0.005).mean() * 100), 2), "within_0.001_pct": round(float((a <= 0.00101).mean() * 100), 2)}
M["k"] = M.magError * rt
R["k_vs_sd_all_spearman"] = round(float(M.k.corr(M.sd_all, method="spearman")), 3); R["k_vs_sd_used_spearman"] = round(float(M.k.corr(M.sd_used, method="spearman")), 3)
R["sd_all_quantiles_10_50_90"] = M.sd_all.quantile([.1, .5, .9]).round(4).tolist(); R["sd_used_quantiles_10_50_90"] = M.sd_used.quantile([.1, .5, .9]).round(4).tolist()
R["k_quantiles_10_50_90"] = M.k.quantile([.1, .5, .9]).round(4).tolist()
json.dump(R, open(os.path.join(out, "28_station.json"), "w"), indent=1); print(json.dumps(R, indent=1))
print(M[["magError", "magNst", "n_used", "sd_all", "sd_used", "k", "phase_err"]].head(15).to_string())
