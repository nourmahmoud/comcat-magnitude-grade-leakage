import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

csv, rdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
which = sys.argv[4:] or ["drift", "formula", "models", "cv", "shap", "cm"]
os.makedirs(out, exist_ok=True)

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
S1C, S2C, S3C = "#257de0", "#f47230", "#00b894"
ORD = {"High": "#0f4a96", "Medium": "#257de0", "Low": "#84b9f3"}
W = 6.25
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 8.5, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "legend.fontsize": 7.5, "legend.frameon": False, "savefig.dpi": 300})


def tidy(ax, grid="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def load(name):
    p = os.path.join(rdir, name)
    return json.load(open(p)) if os.path.exists(p) else None


D, T, CV, SH = load("09_data.json"), load("09_temporal.json"), load("09_cv.json"), load("09_shap.json")

if "drift" in which:
    by = pd.DataFrame(D["by_year"])
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.55), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    for k, col, mk in [("High", "share_high", "o"), ("Medium", "share_medium", "s"), ("Low", "share_low", "^")]:
        ax.plot(by["year"], by[col], color=ORD[k], lw=2, marker=mk, ms=4.5, mec="white", mew=0.8, label=k, zorder=3)
        ax.text(by["year"].iloc[-1] + 0.35, by[col].iloc[-1], f"{k} {by[col].iloc[-1]:.1f}", va="center",
                fontsize=7.5, color=INK)
        ax.text(by["year"].iloc[0], by[col].iloc[0] + 2.6, f"{by[col].iloc[0]:.1f}", va="bottom", ha="center",
                fontsize=7.5, color=INK2)
    ax.axvline(2022.5, color=INK2, lw=0.8, ls=":")
    ax.text(2022.62, 79, "test period", color=INK2, fontsize=7.5, va="top")
    ax.set_xlim(2014.4, 2027.6); ax.set_ylim(0, 80)
    ax.set_xticks(by["year"]); ax.set_xticklabels([f"{y % 100:02d}" for y in by["year"]])
    ax.set_xlabel("year (20xx)"); ax.set_ylabel("share of labelled events (%)")
    ax.set_title("(a) Quality class shares by year", loc="left")
    ax.legend(ncol=3, loc="center left", bbox_to_anchor=(0.0, 0.53), handlelength=1.8)
    tidy(ax)
    ax = axs[1]
    ax.bar(by["year"], by["nst_missing_pct"], color=S1C, width=0.68)
    for x, v in zip(by["year"], by["nst_missing_pct"]):
        ax.text(x, v + 2, f"{v:.1f}" if v < 50 else f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.axvline(2022.5, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(0, 112); ax.set_xticks(by["year"]); ax.set_xticklabels([f"{y % 100:02d}" for y in by["year"]])
    ax.set_xlabel("year (20xx)"); ax.set_ylabel("events with nst missing (%)")
    ax.set_title("(b) Missing location station count (nst)", loc="left")
    tidy(ax)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(out, "fig1_drift.png")); plt.close(fig)
    print("fig1 done")

if "formula" in which:
    raw = pd.read_csv(csv, usecols=["time", "magType", "magError", "magNst"])
    raw["time"] = pd.to_datetime(raw["time"], utc=True, format="ISO8601")
    raw = raw[raw["time"] < pd.Timestamp("2025-12-11", tz="UTC")]
    lm = raw.dropna(subset=["magError", "magNst"])
    F = D["formula"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75))
    spec = [(axs[0], ["mww", "mwr", "mwb"], F["Mw types"], "(a) Moment magnitudes (mww, mwr, mwb)",
             "magError = 0.31/√magNst", (10, 4)),
            (axs[1], ["mb"], F["mb"], "(b) Body wave magnitude (mb)",
             f"magError ≈ {F['mb']['c_fit']:.3f}/√magNst", (31, 13))]
    for ax, types, f, title, flab, (hi, lo) in spec:
        s = lm[lm["magType"].isin(types)]
        ax.scatter(s["magNst"], s["magError"], s=4, color=S1C, alpha=0.22, linewidths=0, rasterized=True)
        n = np.linspace(1, s["magNst"].max(), 600)
        c = 0.31 if types[0] == "mww" else f["c_fit"]
        ax.plot(n, c / np.sqrt(n), color=INK, lw=1.1, ls="--")
        for yv, lab in [(0.10, "0.10"), (0.15, "0.15")]:
            ax.axhline(yv, color=INK2, lw=0.8, ls=":")
            ax.text(1.05, yv + 0.004, lab, ha="left", va="bottom", color=INK2, fontsize=7)
        ax.set_xscale("log"); ax.set_ylim(0, 0.45); ax.set_xlim(0.9, s["magNst"].max() * 1.15)
        ax.set_xlabel("magNst (stations used for the magnitude)"); ax.set_ylabel("magError")
        ax.set_title(title, loc="left")
        rho = f"{f['spearman']:.4f}".replace("-", "−")
        ax.text(0.98, 0.95, f"n = {f['n']:,}\n{flab}\nSpearman ρ = {rho}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=INK, linespacing=1.4)
        ax.text(0.98, 0.60, f"cut offs implied by the curve\nLow: magNst ≤ {lo}\nMedium: {lo + 1} to {hi - 1}\nHigh: magNst ≥ {hi}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2, linespacing=1.4)
        tidy(ax, grid="both")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(out, "fig2_formula.png")); plt.close(fig)
    print("fig2 done")

if "formula_v3" in which:
    R19 = json.load(open(os.path.join(os.path.dirname(os.path.normpath(rdir)), "review", "19_review_data.json")))
    F = R19["formula_clean"]
    raw = pd.read_csv(csv, usecols=["time", "magType", "magError", "magNst", "gap", "dmin", "rms", "horizontalError"])
    raw["time"] = pd.to_datetime(raw["time"], utc=True, format="ISO8601")
    raw = raw[raw["time"] < pd.Timestamp("2025-12-11", tz="UTC")]
    lm = raw.dropna(subset=["magError"]).dropna(subset=["gap", "dmin", "rms", "horizontalError", "magNst"])
    assert len(lm) == R19["n_clean"], len(lm)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75))
    spec = [(axs[0], ["mww", "mwr", "mwb"], F["Mw types"], "(a) Moment magnitudes (mww, mwr, mwb)", "magError = 0.31/√magNst", 0.31),
            (axs[1], ["mb"], F["mb"], "(b) Body wave magnitude (mb)", f"magError ≈ {F['mb']['c_train']:.3f}/√magNst", F["mb"]["c_train"])]
    for ax, types, f, title, flab, c in spec:
        s = lm[lm["magType"].isin(types)]
        hi, lo = f["cut_high_ge"], f["cut_low_le"]
        assert len(s) == f["n"]
        ax.scatter(s["magNst"], s["magError"], s=4, color=S1C, alpha=0.22, linewidths=0, rasterized=True)
        n = np.linspace(1, s["magNst"].max(), 600)
        ax.plot(n, c / np.sqrt(n), color=INK, lw=1.1, ls="--")
        for yv, lab in [(0.10, "0.10"), (0.15, "0.15")]:
            ax.axhline(yv, color=INK2, lw=0.8, ls=":")
            ax.text(1.05, yv + 0.004, lab, ha="left", va="bottom", color=INK2, fontsize=7)
        ax.set_xscale("log"); ax.set_ylim(0, 0.45); ax.set_xlim(0.9, s["magNst"].max() * 1.15)
        ax.set_xlabel("magNst (stations used for the magnitude)"); ax.set_ylabel("magError")
        ax.set_title(title, loc="left")
        rho = f"{f['spearman']:.4f}".replace("-", "−")
        ax.text(0.98, 0.95, f"n = {f['n']:,}\n{flab}\nSpearman ρ = {rho}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=INK, linespacing=1.4)
        ax.text(0.98, 0.60, f"cut offs implied by the curve\nLow: magNst ≤ {lo}\nMedium: {lo + 1} to {hi - 1}\nHigh: magNst ≥ {hi}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2, linespacing=1.4)
        tidy(ax, grid="both")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(out, "fig2_formula.png")); plt.close(fig)
    print("fig2 (v3) done")

if "models" in which:
    models = [("LR", "Logistic regression"), ("DT", "Decision tree"), ("RF", "Random forest"),
              ("XGB", "XGBoost"), ("LGBM", "LightGBM"), ("DNN", "DNN")]
    sets = [("S1", "S1: all 34 inputs", S1C, "o"), ("S2", "S2: without magNst and magType (19)", S2C, "s"),
            ("S3", "S3: without any station count (16)", S3C, "^")]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
    for ax, key, lab, lo in [(axs[0], "acc", "accuracy (%)", 60), (axs[1], "f1_macro", "macro F1 (%)", 20)]:
        ypos = np.arange(len(models))[::-1]
        for (sk, slab, col, mk) in sets:
            xs = [T[f"{sk}|{m}"][key] for m, _ in models]
            ax.scatter(xs, ypos, s=34, color=col, marker=mk, edgecolors="white", linewidths=0.8, zorder=3, label=slab)
        for i, (m, _) in enumerate(models):
            vals = [T[f"{sk}|{m}"][key] for sk, *_ in sets]
            ax.plot([min(vals), max(vals)], [ypos[i]] * 2, color=GRID, lw=1.6, zorder=1)
        for rk, ls, rl in [("MAJ", ":", "always High"), ("LOOKUP", "--", "lookup table")]:
            v = T[rk][key]
            ax.axvline(v, color=INK2 if rk == "MAJ" else INK, lw=0.9, ls=ls, zorder=2)
            ax.text(v + (0.6 if key == "acc" else 1.2), len(models) - 0.45, f"{rl}\n{v:.2f}", fontsize=7, color=INK,
                    va="bottom", ha="left" if rk == "MAJ" else "right" if False else "left")
        ax.set_xlim(lo, 101); ax.set_ylim(-0.6, len(models) + 0.55)
        ax.set_yticks(ypos); ax.set_yticklabels([n for _, n in models])
        ax.set_xlabel(lab)
        tidy(ax, grid="x")
    for ax in axs:
        for t in ax.texts:
            x, y = t.get_position()
            if x > 95:
                t.set_ha("right"); t.set_x(x - (1.2 if ax is axs[0] else 2.4))
    axs[0].set_title("(a) Accuracy on 2023 to 2025", loc="left")
    axs[1].set_title("(b) Macro F1 on 2023 to 2025", loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    fig.savefig(os.path.join(out, "fig3_models.png")); plt.close(fig)
    print("fig3 done")

if "cv" in which and CV is not None:
    folds = CV["folds"]
    xf = np.arange(1, 6)
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
    mlist = [("LR", "LR", S1C, "o"), ("LGBM", "LightGBM", S2C, "s"), ("DNN", "DNN", S3C, "^")]
    for ax, sk, title in [(axs[0], "S1", "(a) S1, all inputs"), (axs[1], "S2", "(b) S2, nst kept"),
                          (axs[2], "S3", "(c) S3, no station counts")]:
        for m, lab, col, mk in mlist:
            ax.plot(xf, CV[f"{sk}|{m}"]["acc"], color=col, lw=2, marker=mk, ms=4.5, mec="white", mew=0.8, label=lab, zorder=3)
        if sk == "S1":
            ax.plot(xf, CV["LOOKUP"]["acc"], color=INK, lw=1, ls="--", label="lookup table", zorder=4)
        maj = CV["MAJ"]["acc"]
        ax.plot(xf, maj, color=INK2, lw=1, ls=":", label="always High", zorder=2)
        ax.set_xticks(xf); ax.set_xlabel("fold"); ax.set_title(title, loc="left")
        ax.set_ylim(30, 102)
        tidy(ax)
    axs[0].set_ylabel("validation accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
    fig.savefig(os.path.join(out, "fig4_cv.png")); plt.close(fig)
    print("fig4 done")

if "shap" in which:
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75))
    for ax, sk, title in [(axs[0], "S1", "(a) LightGBM on S1 (34 inputs)"), (axs[1], "S3", "(b) LightGBM on S3 (16 inputs)")]:
        f = SH[sk]["features"][:10][::-1]; v = SH[sk]["mean_abs_total"][:10][::-1]
        tot = sum(SH[sk]["mean_abs_total"])
        ax.barh(range(len(f)), v, color=S1C, height=0.62)
        for i, val in enumerate(v):
            ax.text(val + max(v) * 0.015, i, f"{val / tot * 100:.1f}%", va="center", fontsize=7, color=INK2)
        ax.set_yticks(range(len(f))); ax.set_yticklabels(f)
        ax.set_xlim(0, max(v) * 1.22)
        ax.set_xlabel("mean |SHAP|, summed over classes")
        ax.set_title(title, loc="left")
        tidy(ax, grid="x")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(out, "fig5_shap.png")); plt.close(fig)
    print("fig5 done")

if "cm" in which:
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    panels = [("LOOKUP", "(a) Lookup table"), ("S1|LGBM", "(b) LightGBM, S1"), ("S3|LGBM", "(c) LightGBM, S3")]
    cls = ["High", "Medium", "Low"]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.35))
    for ax, (k, title) in zip(axs, panels):
        cm = np.array(T[k]["cm"]); rp = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(rp, cmap=cmap, vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}\n{rp[i, j]:.1f}%", ha="center", va="center", fontsize=6.8,
                        color="white" if rp[i, j] > 55 else INK, linespacing=1.25)
        ax.set_xticks(range(3)); ax.set_xticklabels(cls); ax.set_yticks(range(3))
        ax.set_yticklabels(cls if ax is axs[0] else [])
        ax.set_xlabel("predicted class")
        if ax is axs[0]:
            ax.set_ylabel("true class")
        ax.set_title(f"{title}\nacc {T[k]['acc']:.2f}%, macro F1 {T[k]['f1_macro']:.2f}%", loc="left", fontsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(out, "fig6_cm.png")); plt.close(fig)
    print("fig6 done")
