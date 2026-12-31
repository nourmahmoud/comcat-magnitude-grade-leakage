import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
csv, out = sys.argv[1:3]

raw = pd.read_csv(csv, low_memory=False); raw["time"] = pd.to_datetime(raw["time"], utc=True, format="ISO8601")
raw = raw[raw.time < pd.Timestamp("2025-12-11", tz="UTC")].sort_values("time").reset_index(drop=True)
lab = raw.dropna(subset=["magError"]); d = lab.dropna(subset=["gap", "dmin", "rms", "horizontalError", "magNst"]).reset_index(drop=True)
tr = d[d.time < pd.Timestamp("2023-01-01", tz="UTC")]; te = d[d.time >= pd.Timestamp("2023-01-01", tz="UTC")]
grade = [int((d.magError <= .10).sum()), int(((d.magError > .10) & (d.magError <= .15)).sum()), int((d.magError > .15).sum())]
assert (len(raw), len(raw) - len(lab), len(lab) - len(d), len(d), len(tr), len(te)) == (81237, 2234, 481, 78522, 56440, 22082) and grade == [49961, 19760, 8801]
yr = lambda t: t.year + (t.day_of_year - 1 + t.hour / 24) / (366 if t.is_leap_year else 365)
size = len(tr) // 6; folds = [(len(tr) - (5 - k) * size, len(tr) - (4 - k) * size) for k in range(5)]
assert size == 9406 and folds[0][0] == 9410 and folds[4][0] == 47034 and str(tr.time.iloc[47034])[:10] == "2021-10-07"
edge = lambda i: yr(tr.time.iloc[i]) if i < len(tr) else 2023.0
GROUPS = [("Location,\nquality", 9, "n", "1110"), ("Other\nengineered", 7, "n", "1110"), ("nst and two\nbuilt from it", 3, "p", "1100"),
          ("Network_\nQuality", 1, "d", "1000"), ("magNst\n($N$)", 1, "d", "1001"), ("magType\n($t$)", 13, "d", "1001")]
assert [sum(g[1] for g in GROUPS if g[3][s] == "1") for s in range(4)] == [34, 19, 16, 14]
PAR = [(34 * 64 + 64, 4 * 64), (64 * 32 + 32, 4 * 32), (32 * 16 + 16, 4 * 16), (16 * 3 + 3, 0)]; assert sum(map(sum, PAR)) == 5347

INK, G2, G3, BL, OR = "#1a1a1a", "#555555", "#b5b5b5", "#0072B2", "#D55E00"
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 7, "text.color": INK,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "hatch.linewidth": 0.5})
W, H = 7.28, 3.57
fig = plt.figure(figsize=(W, H))
def layer(dy):
    a = fig.add_axes([0, 0, 1, 1]); a.set_xlim(0, W); a.set_ylim(dy, H + dy); a.axis("off"); a.patch.set_alpha(0); return a
ax = layer(0.175)
T = lambda x, y, s, fs=7, **k: ax.text(x, y, s, fontsize=fs, **{"ha": "center", "va": "center", "linespacing": 1.25, **k})
def panel(x, y, k, s): T(x, y, k, 8.5, ha="left", weight="bold"); T(x + 0.22, y, s, 8, ha="left", weight="bold")
def arrow(p, q, c=INK, ls="-", lw=0.8, cs="arc3"): ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=cs))
def node(x, y, w, h, head, body, ec=INK, fs=6.6):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=ec, lw=0.8))
    T(x + w / 2, y + h - 0.095, head, 7, weight="bold", color=ec); T(x + w / 2, y + (h - 0.15) / 2, body, fs)

panel(0.03, 3.66, "(a)", "Workflow and leakage path")
Y1, H1, Y2, H2 = 2.95, 0.57, 2.22, 0.50
node(0.05, Y1, 1.27, H1, "ComCat snapshot", "$M$ ≥ 4.5, 1 Jan 2015 to\n10 Dec 2025, $n$ = 81,237")
node(1.62, Y1, 1.27, H1, "Retained events", "2,234 without magError and\n481 incomplete removed\n$n$ = 78,522", fs=6.3)
node(3.19, Y1, 1.10, H1, "Inputs $\\mathbf{x}$", "feature sets\nS1, S2, S3, S4")
node(4.59, Y1, 1.27, H1, "Predictors $\\hat{y}$ = $f$($\\mathbf{x}$)", "3 rules: majority, lookup, formula\n6 models: LR, DT, RF,\nXGBoost, LightGBM, DNN", fs=6.0)
node(6.16, Y1, 1.07, H1, "Evaluation", "$\\hat{y}$ against $y$\non later events")
for a, b in ((1.32, 1.62), (2.89, 3.19), (4.29, 4.59), (5.86, 6.16)): arrow((a, Y1 + H1 / 2), (b, Y1 + H1 / 2))
node(1.62, Y2, 1.27, H2, "Generating fields", "station count $N$ (magNst)\nmagnitude type $t$ (magType)", ec=OR, fs=6.3)
node(3.19, Y2, 1.10, H2, "magError", "$e$ ≈ $c_t$ / √$N$", ec=OR, fs=7.5)
node(4.59, Y2, 2.64, H2, "Quality grade $y$", "High: $e$ ≤ 0.10          Medium: 0.10 < $e$ ≤ 0.15          Low: $e$ > 0.15\n$n$ = 49,961                       $n$ = 19,760                       $n$ = 8,801", fs=6.1)
arrow((2.255, Y1), (2.255, Y2 + H2)); arrow((2.89, Y2 + H2 / 2), (3.19, Y2 + H2 / 2), OR, lw=1.3); arrow((4.29, Y2 + H2 / 2), (4.59, Y2 + H2 / 2), OR, lw=1.3)
arrow((2.80, Y2 + H2), (3.42, Y1), OR, "--", 1.1); T(3.46, 2.835, "inputs of S1 and S4", 6.3, ha="left", color=OR)
arrow((6.695, Y2 + H2), (6.695, Y1)); T(6.66, 2.835, "target", 6.3, ha="right", color=G2)

ax = layer(0.125); panel(0.03, 2.04, "(b)", "Feature sets"); x0, cw, rh, top = 0.33, 0.53, 0.125, 1.60
for j, (name, n, rel, m) in enumerate(GROUPS):
    xc = x0 + (j + .5) * cw; T(xc, top + 0.215, name, 6.2, linespacing=1.05); T(xc, top + 0.055, str(n), 6.2, color=G2)
    for s in range(4):
        on = m[s] == "1"; fc, hat, ec = {"n": ("#d9d9d9", "", G2), "p": ("#cfe3f0", "////", BL), "d": (OR, "", OR)}[rel]
        ax.add_patch(Rectangle((x0 + j * cw + .02, top - (s + 1) * rh + .01), cw - .04, rh - .02, fc=fc if on else "white", ec=ec if on else "#dddddd", hatch=hat if on else "", lw=0.5))
T(x0 - .05, top + 0.055, "$p$", 6.4, ha="right", color=G2); T(x0 + 6 * cw + .15, top + 0.055, "total", 6.2, color=G2)
for s, n in enumerate((34, 19, 16, 14)): yy = top - (s + .5) * rh; T(x0 - .05, yy, f"S{s + 1}", 6.8, ha="right", weight="bold"); T(x0 + 6 * cw + .15, yy, str(n), 6.8)
for x, fc, hat, ec, t in ((0.33, "#d9d9d9", "", G2, "no relation by construction"), (1.75, "#cfe3f0", "////", BL, "proxy"), (2.24, OR, "", OR, "generates or contains $N$ or $t$")):
    ax.add_patch(Rectangle((x, 0.985), 0.10, 0.07, fc=fc, ec=ec, hatch=hat, lw=0.5)); T(x + 0.13, 1.02, t, 6.1, ha="left")

panel(3.92, 2.04, "(c)", "Time ordered validation"); X0, X1 = 4.38, 7.17; sx = lambda t: X0 + (t - 2015) / 11 * (X1 - X0); rh = 0.105; top = 1.92
def bar(a, b, y, fc, hat="", ec=INK): ax.add_patch(Rectangle((sx(a), y), sx(b) - sx(a), rh - .025, fc=fc, ec=ec, hatch=hat, lw=0.5))
for k, (a, b) in enumerate(folds): y = top - (k + 1) * rh; bar(2015, edge(a), y, "#d9d9d9", ec=G2); bar(edge(a), edge(b), y, "#cfe3f0", "////", BL); T(X0 - .05, y + .04, f"Fold {k + 1}", 6.2, ha="right")
y = top - 6 * rh - .06; end = yr(te.time.iloc[-1]); bar(2015, 2023, y - .02, "#d9d9d9", ec=G2); bar(2023, end, y - .02, BL, ec=BL)
T(X0 - .05, y + .02, "Final", 6.2, ha="right"); T(sx(2019), y + .018, "training, $n$ = 56,440", 6.1); T(sx((2023 + end) / 2), y + .018, "test, $n$ = 22,082", 6.1, color="white")
ya = y - .06; ax.plot([X0, X1], [ya, ya], color=INK, lw=0.6); ax.plot([sx(2023)] * 2, [ya, top], color=INK, lw=0.7, ls=":")
for t in range(2015, 2027): ax.plot([sx(t)] * 2, [ya, ya - .03], color=INK, lw=0.6)
for t in range(2015, 2027, 2): T(sx(t), ya - .085, str(t), 6)
for yy, fc, hat, ec, t in ((1.80, "#d9d9d9", "", G2, "training"), (1.66, "#cfe3f0", "////", BL, "validation")): ax.add_patch(Rectangle((sx(2023) + .10, yy - .035), 0.10, 0.07, fc=fc, ec=ec, hatch=hat, lw=0.5)); T(sx(2023) + .24, yy, t, 6.1, ha="left")

ax = layer(0); T(0.03, 0.71, "(d)", 8.5, ha="left", weight="bold"); T(0.25, 0.71, "Deep neural\nnetwork on S1", 8, ha="left", va="top", weight="bold", linespacing=1.15); ax.texts[-1].set_y(0.775); cy, hh = 0.425, 0.205; XS = [1.50, 2.75, 4.02, 5.29, 6.50]; NN = [7, 7, 6, 5, 3]; SZ = [34, 64, 32, 16, 3]
pos = []
for x, k, s in zip(XS, NN, SZ):
    ys = np.linspace(cy + hh, cy - hh, 7)[(7 - k) // 2:(7 - k) // 2 + k] if k != 6 else np.linspace(cy + hh * .84, cy - hh * .84, 6); pos.append([(x, v) for i, v in enumerate(ys) if s == 3 or i != (k - 1) - 1])
for a, b in zip(pos, pos[1:]):
    for p in a:
        for q in b: ax.plot([p[0], q[0]], [p[1], q[1]], color=G3, lw=0.25, zorder=1)
for i, ps in enumerate(pos):
    for p in ps: ax.add_patch(plt.Circle(p, 0.027, fc="white" if i in (0,) else (BL if i < 4 else "white"), ec=INK if i in (0, 4) else BL, lw=0.7, zorder=3))
    if i < 4: gap = (ps[-1][1] + ps[-2][1]) / 2; [ax.add_patch(plt.Circle((ps[0][0], gap + dy), 0.006, fc=INK, ec="none", zorder=4)) for dy in (-.018, 0, .018)]
for x, s in zip(XS, ("$\\mathbf{x}$ (34)", "$\\mathbf{h}_1$ (64)", "$\\mathbf{h}_2$ (32)", "$\\mathbf{h}_3$ (16)", "$\\hat{\\mathbf{p}}$ (3)")): T(x + (.06 if x > 6 else 0), 0.71, s, 7)
for p, t in zip(pos[4], ("High", "Medium", "Low")): T(p[0] + .08, p[1], t, 6.1, ha="left")
T(0.05, 0.135, "Layer", 6.3, ha="left", color=G2); T(0.05, 0.035, "Parameters", 6.3, ha="left", color=G2); T(XS[0], 0.135, "scaled inputs", 6.3)
for x, (a, b) in zip(XS[1:], PAR): T(x, 0.135, "dense, ReLU, BN, dropout 0.4" if b else "dense, softmax", 6.2); T(x, 0.035, f"{a:,} + {b}" if b else str(a), 6.3)
for e in ("png", "pdf", "svg"): fig.savefig(os.path.join(out, "figA_design." + e), dpi=600, facecolor="white")
print("fold edges", [(round(edge(a), 2), round(edge(b), 2)) for a, b in folds], "last test event", te.time.iloc[-1])
