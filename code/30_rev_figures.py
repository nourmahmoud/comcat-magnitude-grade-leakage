import sys, os, json, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
root = sys.argv[1]; rev = os.path.join(root, "results", "rev2"); out = os.path.join(root, "paper", "figs_r1"); os.makedirs(out, exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
S1C, S2C, S3C = "#257de0", "#f47230", "#00b894"; W = 6.25
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "legend.fontsize": 7.5, "legend.frameon": False, "savefig.dpi": 300})
for f in ["fig1_drift.png", "fig2_formula.png", "fig4_cv.png", "fig5_shap.png"]:
    shutil.copyfile(os.path.join(root, "paper", "figs_v3", f), os.path.join(out, f))
def tidy(ax, grid="both"):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(True, axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)

fig, ax = plt.subplots(figsize=(W, 4.15)); ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")
def box(x, y, w, h, title, body="", fc="#f3f7fd", ec=S1C):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=ec, lw=0.9))
    if body:
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=7.6, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 4.9, body, ha="center", va="top", fontsize=6.7, color=INK, linespacing=1.3)
    else: ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7, color=INK, linespacing=1.25)
def arr(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=8))
ax.text(0, 65, "(a) Workflow", fontsize=8.5, weight="bold", va="top", color=INK)
box(0, 45, 22, 16, "ComCat snapshot", "81,237 events, M ≥ 4.5\n2015 to 10 December 2025\n78,522 after cleaning")
box(26, 45, 22, 16, "Label", "magError graded\nHigh ≤ 0.10 < Medium\n≤ 0.15 < Low")
box(52, 45, 22, 16, "Origin of the label", "magError against magNst\nby magnitude type, and\nstation scatter of mb")
box(78, 45, 22, 16, "Time split", "training 2015 to 2022\n(56,440 events), test\n2023 to 2025 (22,082)")
for x in (22, 48, 74): arr(x, 53, x + 4, 53)
box(0, 23, 30, 17, "Input sets", "S1: all 34 inputs\nS2: without magNst and magType\nS3: without any station count\nS4: magNst and magType only")
box(35, 24, 30, 16, "Predictors on the same inputs", "rules: majority, lookup table, formula\nmodels: LR, DT, RF, XGBoost,\nLightGBM, DNN")
box(70, 24, 30, 16, "Evaluation", "macro F1, MCC, accuracy, classes\npaired tests, block bootstrap\nfive time ordered folds")
arr(89, 45, 89, 42.6); ax.plot([15, 89], [42.6, 42.6], color=INK2, lw=0.9); arr(15, 42.6, 15, 40); arr(30, 32, 35, 32); arr(65, 32, 70, 32)
ax.text(0, 20.6, "(b) Deep neural network (5,347 parameters on S1)", fontsize=8.5, weight="bold", va="top", color=INK)
for i, (t, w) in enumerate([("34 scaled\ninputs", 13), ("Dense 64\nReLU, batch norm\ndropout 0.4", 19), ("Dense 32\nReLU, batch norm\ndropout 0.4", 19), ("Dense 16\nReLU, batch norm\ndropout 0.4", 19), ("Softmax\nHigh, Medium, Low", 18)]):
    x = [0, 16, 38, 60, 82][i]; box(x, 5, w, 11, t, fc="#fdf5f0" if 0 < i < 4 else "#f3f7fd", ec=S2C if 0 < i < 4 else S1C)
    if i: arr([0, 13, 35, 57, 79][i], 10.5, x, 10.5)
for x, t in [(25.5, "2,240 + 256"), (47.5, "2,080 + 128"), (69.5, "528 + 64"), (91, "51")]: ax.text(x, 3.6, t, ha="center", va="top", fontsize=6.8, color=INK2)
ax.text(0, 3.6, "parameters:", fontsize=6.8, va="top", color=INK2)
fig.subplots_adjust(0.01, 0.01, 0.99, 0.99); fig.savefig(os.path.join(out, "figA_workflow.png")); plt.close(fig)

T = pd.read_csv(os.path.join(rev, "28_station_magnitudes.csv")); M = T[(T.magType == "mb") & (T.n_vals == T.magNst)].copy()
w = [np.array(json.load(open(os.path.join(rev, "station_mags", i + ".json")))["mags"]["mb"]["w"]) for i in M.id]
M["neff"] = [x.sum() ** 2 / (x ** 2).sum() if x.sum() > 0 else np.nan for x in w]; M["k"] = M.magError * np.sqrt(M.magNst)
R = json.load(open(os.path.join(rev, "29_station_weights.json")))
fig, axs = plt.subplots(1, 2, figsize=(W, 2.75)); ax = axs[0]
ax.scatter(M.sd_all, M.k, s=9, color=S1C, alpha=0.45, linewidths=0); lim = (0.15, 0.95)
ax.plot(lim, lim, color=INK, lw=1, ls="--"); ax.text(0.80, 0.86, "equal", fontsize=7, color=INK, ha="right")
ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_xlabel("standard deviation of the station mb values"); ax.set_ylabel("magError × √magNst")
ax.set_title("(a) Reported against actual scatter", loc="left"); ax.text(0.98, 0.05, f"n = {len(M)}\nSpearman ρ = {R['k~sd_all'][0]:.2f}", transform=ax.transAxes, ha="right", fontsize=7.5); tidy(ax)
ax = axs[1]; ax.scatter(M.neff, M.magError, s=9, color=S1C, alpha=0.45, linewidths=0); n = np.linspace(1, M.neff.max(), 500)
ax.plot(n, R["n_eff"]["c"] / np.sqrt(n), color=INK, lw=1.1, ls="--"); ax.set_xscale("log"); ax.set_ylim(0, 0.32); ax.set_xlim(1.7, M.neff.max() * 1.15)
ax.set_xlabel("effective number of weighted stations"); ax.set_ylabel("magError"); ax.set_title("(b) magError and the weighted stations", loc="left")
ax.text(0.98, 0.95, f"magError ≈ {R['n_eff']['c']:.3f}/√n\nR² = {R['n_eff']['r2']:.4f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.5); tidy(ax)
fig.tight_layout(w_pad=2); fig.savefig(os.path.join(out, "figB_station.png")); plt.close(fig)

Z = json.load(open(os.path.join(rev, "27_tune.json"))); O = json.load(open(os.path.join(root, "results", "pathA", "09_temporal.json")))
models = [("LR", "Logistic regression"), ("DT", "Decision tree"), ("RF", "Random forest"), ("XGB", "XGBoost"), ("LGBM", "LightGBM"), ("DNN", "DNN")]
sets = [("S1", "S1: all 34 inputs", S1C, "o"), ("S2", "S2: without magNst and magType (19)", S2C, "s"), ("S3", "S3: without any station count (16)", S3C, "^")]
fig, axs = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True); y = np.arange(6)[::-1]
for ax, key, lab, lo in [(axs[0], "acc", "accuracy (%)", 60), (axs[1], "f1_macro", "macro F1 (%)", 20)]:
    for i, (m, _) in enumerate(models):
        v = [Z[f"{s}|{m}"]["test"][key] for s, *_ in sets]; ax.plot([min(v), max(v)], [y[i]] * 2, color=GRID, lw=1.6, zorder=1)
    for s, l, c, mk in sets: ax.scatter([Z[f"{s}|{m}"]["test"][key] for m, _ in models], y, s=34, color=c, marker=mk, edgecolors="white", linewidths=0.8, zorder=3, label=l)
    for rk, ls, rl in [("MAJ", ":", "always High"), ("LOOKUP", "--", "lookup table")]:
        v = O[rk][key]; ax.axvline(v, color=INK2 if rk == "MAJ" else INK, lw=0.9, ls=ls, zorder=2); right = rk == "LOOKUP"
        ax.text(v + (-0.6 if right else 0.6), 5.55, f"{rl}\n{v:.2f}", fontsize=7, color=INK, va="bottom", ha="right" if right else "left")
    ax.set_xlim(lo, 101); ax.set_ylim(-0.6, 6.55); ax.set_yticks(y); ax.set_yticklabels([n for _, n in models]); ax.set_xlabel(lab); tidy(ax, "x")
axs[0].set_title("(a) Accuracy, 2023 to 2025", loc="left"); axs[1].set_title("(b) Macro F1, 2023 to 2025", loc="left")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.4)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5); fig.savefig(os.path.join(out, "fig3_models.png")); plt.close(fig)

cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]); cls = ["High", "Medium", "Low"]
fig, axs = plt.subplots(1, 3, figsize=(W, 2.35))
for ax, r, title in zip(axs, [O["LOOKUP"], Z["S1|XGB"]["test"], Z["S3|RF"]["test"]], ["(a) Lookup table", "(b) XGBoost, S1", "(c) RF, S3"]):
    cm = np.array(r["cm"]); rp = cm / cm.sum(1, keepdims=True) * 100; ax.imshow(rp, cmap=cmap, vmin=0, vmax=100)
    for i in range(3):
        for j in range(3): ax.text(j, i, f"{cm[i, j]:,}\n{rp[i, j]:.1f}%", ha="center", va="center", fontsize=6.8, color="white" if rp[i, j] > 55 else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(cls); ax.set_yticks(range(3)); ax.set_yticklabels(cls if ax is axs[0] else []); ax.set_xlabel("predicted class")
    if ax is axs[0]: ax.set_ylabel("true class")
    ax.set_title(f"{title}\nacc {r['acc']:.2f}%, macro F1 {r['f1_macro']:.2f}%", loc="left", fontsize=8); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout(w_pad=0.8); fig.savefig(os.path.join(out, "fig6_cm.png")); plt.close(fig)
print("done", os.listdir(out))
