import sys, os, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = sys.argv[1]
RV = os.path.join(ROOT, "results", "review")
PA = os.path.join(ROOT, "results", "pathA")
TXT = os.path.join(ROOT, "paper", "v3_text", "manuscript_v3.txt")
L = lambda n: json.load(open(os.path.join(RV, n), encoding="utf-8"))
D19, PRED, SEEDS, PCA_, THR, CLEAN, SPAT = (L("19_review_data.json"), L("20_pred.json"), L("20_seeds.json"), L("20_pca.json"),
                                            L("20_thr.json"), L("20_clean.json"), L("20_spatial.json"))
TUNE = L("20_tune.json") if os.path.exists(os.path.join(RV, "20_tune.json")) else None
NST = L("20_nst.json") if os.path.exists(os.path.join(RV, "20_nst.json")) else None
DNNT = L("20_dnnT.json") if os.path.exists(os.path.join(RV, "20_dnnT.json")) else None
T9 = json.load(open(os.path.join(PA, "09_temporal.json")))
CV9 = json.load(open(os.path.join(PA, "09_cv.json")))
MN = {"LR": "LR", "DT": "DT", "RF": "RF", "XGB": "XGBoost", "LGBM": "LightGBM", "DNN": "DNN"}
RN = {"MAJ": ("Always High", "None"), "LOOKUP": ("Lookup table", "magType, magNst"), "FORMULA": ("Formula", "magType, magNst")}
f2 = lambda v: f"{v:.2f}"
f4 = lambda v: f"{v:.4f}"
neg = lambda s: s.replace("-", "−")
fmtn = lambda v: f"{v:,}"


def method(key):
    if key in RN:
        return RN[key]
    s, m = key.split("|")
    return MN[m], s


out = ["@APPENDIX", "@H1 Appendix A. Additional analyses",
       "@P0 The tables of this appendix answer specific questions about the main analysis. All of them use the retained events of section 4.1, the training period from 2015 to 2022 and the test period from 1 January 2023 to 10 December 2025, unless stated otherwise. The code that produces them is archived with the data."]


def table(key, cap, colw, align, rows, note=None):
    assert sum(colw) == 9000, (key, sum(colw))
    out.append(f"@TAB {key} | {cap}")
    out.append("@COLW " + ",".join(str(c) for c in colw))
    out.append("@ALIGN " + ",".join(align))
    for r in rows:
        assert len(r) == len(colw), (key, r)
        out.append("@ROW " + " | ".join(str(c) for c in r))
    out.append("@ENDTAB")
    if note:
        out.append("@TNOTE " + note)


out.append("@H2 A.1. The relation between magError and magNst")
F = D19["formula_clean"]; K = D19["k_percentiles"]
rows = [["Magnitude type", "c, 2015 to 2022", "c, 2023 to 2025", "c by year", "Within 0.005, test (%)", "RMSE", "Maximum error", "Spearman ρ",
         "Median k (10th to 90th percentile)"]]
for g, lab in [("mb", "mb"), ("mww", "mww"), ("mwr", "mwr"), ("mwb", "mwb"), ("Mw types", "mww, mwr and mwb")]:
    f = F[g]
    kk = f"{K[g]['50']:.4f} ({K[g]['10']:.4f} to {K[g]['90']:.4f})" if g in K else ""
    rows.append([lab, f4(f["c_train"]), f4(f["c_test"]), f"{f['c_year_min']:.4f} to {f['c_year_max']:.4f}", f2(f["test"]["within_0.005"]),
                 f4(f["all"]["rmse"]), f4(f["all"]["max_abs"]), neg(f4(f["spearman"])), kk])
table("fitdetail", "Fit of magError = c/√magNst by magnitude type: stability over time, error measures and the station spread k = magError√magNst.",
      [1100, 800, 800, 1100, 950, 750, 1150, 1050, 1300], ["L"] + ["C"] * 8, rows,
      "c is fitted by least squares (equation {eq:cfit}) on the period given. The root mean square error (RMSE) and the maximum error compare magError with the curve of the training constant over all retained events of the type, and Spearman ρ is the rank correlation between magError and magNst over the same events. k is given for single magnitude types. A few mwr events of the training period lie far from the curve and cause its RMSE and maximum error, while all mwr events of the test period lie within 0.005 of the curve.")
rows = [["Label", "Events", "Training", "Test", "High", "Medium", "Low", "c, training", "Within 0.005 (%)", "Lookup accuracy, test (%)"]]
for r in D19["other_types"]:
    rows.append([r["magType"], fmtn(r["n"]), fmtn(r["n_train"]), fmtn(r["n_test"]), fmtn(r["high"]), fmtn(r["medium"]), fmtn(r["low"]),
                 "" if r["c_train"] is None else f4(r["c_train"]), "" if r["within_0.005_train_c"] is None else f2(r["within_0.005_train_c"]),
                 "" if r["lookup_test_acc"] is None else f2(r["lookup_test_acc"])])
table("othertypes", "The 169 retained events with other magnitude labels.", [1100, 850, 1000, 650, 700, 1000, 650, 1000, 900, 1150],
      ["L"] + ["C"] * 9, rows,
      "The constant c is fitted on the training events of labels with at least five of them, and within 0.005 is the share of all events of the label whose magError lies within 0.005 of c/√magNst. For these labels magError does not follow c/√magNst, and the lookup table classified 14 of the 39 test events with the label ml correctly. Empty cells mean that the label has too few events for the value.")

out.append("@H2 A.2. Per class results, intervals and paired tests")
order = ["MAJ", "LOOKUP", "FORMULA", "S4|LGBM"] + [f"{s}|{m}" for s in ["S1", "S2", "S3"] for m in ["LR", "DT", "RF", "XGB", "LGBM", "DNN"]]
rows = [["Method", "P (H)", "R (H)", "F1 (H)", "P (M)", "R (M)", "F1 (M)", "P (L)", "R (L)", "F1 (L)"]]
for k in order:
    if k == "MAJ":
        continue
    pc = PRED["per_class"][k]; mth, inp = method(k)
    rows.append([mth if k in RN else f"{mth} {inp}"] + [f2(pc[x][c]) for c in range(3) for x in ["precision", "recall", "f1"]])
table("perclass", "Precision (P), recall (R) and F1 of the classes High (H), Medium (M) and Low (L) on the test period (percentages).", [1350] + [850] * 9, ["L"] + ["C"] * 9, rows,
      "Test period: 15,087 High, 5,263 Medium and 1,732 Low events. The two rules use magType and magNst, and the learned models are named with their feature set and use the seed 42. Always predicting High has a recall of 100% and an F1 of 81.18% for High and zero for the other classes.")
rows = [["Method", "Inputs", "Accuracy", "Wilson interval", "Week bootstrap interval", "Macro F1", "Week bootstrap interval"]]
for k in order:
    mth, inp = method(k); b = PRED["bootstrap_weeks"]["ci"][k]
    t = T9[k] if k in T9 else T9.get(k)
    rows.append([mth, inp, f2(t["acc"]), f"{t['acc_ci95'][0]:.2f} to {t['acc_ci95'][1]:.2f}", f"{b['acc_ci'][0]:.2f} to {b['acc_ci'][1]:.2f}",
                 f2(t["f1_macro"]), f"{b['f1_macro_ci'][0]:.2f} to {b['f1_macro_ci'][1]:.2f}"])
table("intervals", "95% intervals of the test accuracy and macro F1 (percentages).", [1300, 1150, 1000, 1400, 1400, 1000, 1750], ["L", "L"] + ["C"] * 5, rows,
      f"The Wilson interval treats events as independent (equation {{eq:wilson}}). The week bootstrap resamples the {PRED['bootstrap_weeks']['n_weeks']} calendar weeks of the test period {PRED['bootstrap_weeks']['B']:,} times and takes the 2.5th and 97.5th percentiles.")
PN = {"S1|LGBM vs LOOKUP": "LightGBM S1 versus lookup table", "S1|LGBM vs S4|LGBM": "LightGBM S1 versus LightGBM S4",
      "S4|LGBM vs LOOKUP": "LightGBM S4 versus lookup table", "S1|LGBM vs S1|XGB": "LightGBM S1 versus XGBoost S1",
      "S1|DNN vs S1|LGBM": "DNN S1 versus LightGBM S1", "LOOKUP vs FORMULA": "Lookup table versus formula",
      "S3|XGB vs S3|LR": "XGBoost S3 versus LR S3", "S3|RF vs S3|LGBM": "RF S3 versus LightGBM S3"}


def pfmt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


rows = [["Comparison", "Accuracy difference", "95% interval", "Macro F1 difference", "95% interval", "Only first correct", "Only second correct", "McNemar p"]]
for r in PRED["paired"]:
    rows.append([PN[r["pair"]], neg(f2(r["acc_diff"])), neg(f"{r['acc_diff_ci'][0]:.2f} to {r['acc_diff_ci'][1]:.2f}"), neg(f2(r["f1_diff"])),
                 neg(f"{r['f1_diff_ci'][0]:.2f} to {r['f1_diff_ci'][1]:.2f}"), fmtn(r["only_first_correct"]), fmtn(r["only_second_correct"]), pfmt(r["mcnemar_exact_p"])])
table("paired", "Paired comparisons on the 22,082 test events.", [1900, 1150, 1000, 1150, 1000, 900, 900, 1000], ["L"] + ["C"] * 7, rows,
      "Differences are the first method minus the second, in percentage points, computed from unrounded values. The intervals come from the week bootstrap. The exact McNemar test uses the events that only one of the two methods classified correctly.")
rows = [["Model", "Inputs", "Accuracy, mean ± SD", "Accuracy, range", "Macro F1, mean ± SD"]]
for s in ["S1", "S2", "S3"]:
    for m in ["LR", "DT", "RF", "XGB", "LGBM", "DNN"]:
        r = SEEDS[f"{s}|{m}"]
        rows.append([MN[m], s, f"{r['acc']['mean']:.2f} ± {r['acc']['sd']:.2f}", f"{r['acc']['min']:.2f} to {r['acc']['max']:.2f}",
                     f"{r['f1_macro']['mean']:.2f} ± {r['f1_macro']['sd']:.2f}"])
table("seeds", "Test results over five seeds (42, 1, 2, 3 and 4), percentages.", [1500, 1000, 2200, 2200, 2100], ["L", "L", "C", "C", "C"], rows,
      "SD is the standard deviation over the seeds. LR, XGBoost and LightGBM involve no random sampling with the settings of table {tab:models}, so their results do not depend on the seed.")

out.append("@H2 A.3. Tuned settings, missing nst values and the validation split of the DNN")
if TUNE:
    def hpfmt(m, hp):
        if not hp:
            return "settings of table {tab:models}"
        parts = []
        for k_ in ["C", "learning_rate", "max_depth", "num_leaves", "min_samples_leaf", "n_estimators", "units", "dropout"]:
            if k_ not in hp:
                continue
            v = hp[k_]
            if k_ == "C":
                parts.append(f"C = {v}")
            elif k_ == "learning_rate":
                parts.append(f"learning rate {v}")
            elif k_ == "max_depth":
                parts.append("no depth limit" if v is None else f"max_depth = {v}")
            elif k_ == "num_leaves":
                parts.append(f"{v} leaves")
            elif k_ == "min_samples_leaf":
                parts.append(f"min_samples_leaf = {v}")
            elif k_ == "n_estimators":
                parts.append(f"{v:,} trees")
            elif k_ == "units":
                parts.append(f"layers of {v[0]}, {v[1]} and {v[2]} units")
            elif k_ == "dropout":
                parts.append(f"dropout {v}")
        assert len(parts) == len(hp), hp
        return ", ".join(parts)
    rows = [["Model", "Inputs", "Chosen settings", "Validation macro F1", "Test accuracy", "Test macro F1", "Accuracy change"]]
    for s in ["S1", "S3"]:
        for m in ["LR", "DT", "RF", "XGB", "LGBM", "DNN"]:
            r = TUNE[f"{s}|{m}"]; best = max(r["candidates"], key=lambda c: c["val_f1"])
            rows.append([MN[m], s, hpfmt(m, r["chosen"]), f2(best["val_f1"]), f2(r["test"]["acc"]), f2(r["test"]["f1_macro"]),
                         neg(f"{r['test']['acc'] - T9[f'{s}|{m}']['acc']:+.2f}").replace("+", "")])
    import datetime
    dfmt = lambda s: (lambda d: f"{d.day} {d.strftime('%B')} {d.year}")(datetime.date.fromisoformat(s))
    table("tune", f"Settings chosen on a time ordered validation block ({TUNE['val_start'][:4]} to {TUNE['val_end'][:4]}) and their test results (percentages).",
          [1100, 850, 2650, 1200, 1050, 1000, 1150], ["L", "L", "L", "C", "C", "C", "C"], rows,
          f"The models were fitted on the first {TUNE['fit_rows']:,} training events and compared by macro F1 on the last {TUNE['val_rows']:,}, from {dfmt(TUNE['val_start'])} to {dfmt(TUNE['val_end'])}. The chosen settings were then refitted on the whole training period. The search included the settings of table {{tab:models}}, and the other candidates of XGBoost and LightGBM stopped early on the validation block (at most 2,000 trees). The DNN stopped early on the same block and was refitted on the whole training period for the best number of epochs. The accuracy change is relative to table {{tab:test}}.")
if NST and DNNT:
    rows = [["Variant", "Model", "Cross validation accuracy", "Fold 5 accuracy", "Test accuracy", "Test macro F1"]]
    VN = {"S1+ind": "S1 with missingness indicator", "S1 native": "S1, missing values kept", "S1n": "S1 without nst and the three inputs built from it",
          "S2+ind": "S2 with missingness indicator", "S2 native": "S2, missing values kept"}
    for v in ["S1+ind", "S1 native", "S1n", "S2+ind", "S2 native"]:
        for m in ["LR", "DT", "RF", "XGB", "LGBM", "DNN"]:
            k = f"{v}|{m}"
            if k not in NST:
                continue
            r = NST[k]
            rows.append([VN[v], MN[m], f"{r['acc_mean']:.2f} ± {r['acc_sd']:.2f}", f2(r["fold5_acc"]), f2(r["test"]["acc"]), f2(r["test"]["f1_macro"])])
    for s in ["S1", "S2", "S3"]:
        cv = DNNT[f"{s}|cv"]; te = DNNT[f"{s}|test"]
        rows.append([f"{s}, time ordered early stopping", "DNN", f"{cv['acc_mean']:.2f} ± {cv['acc_sd']:.2f}", f2(cv["fold5_acc"]),
                     f"{te['acc']['mean']:.2f} ± {te['acc']['sd']:.2f}", f"{te['f1_macro']['mean']:.2f} ± {te['f1_macro']['sd']:.2f}"])
    table("nstvar", "Handling of missing nst values and time ordered early stopping of the DNN (percentages).", [2700, 1000, 1700, 1100, 1200, 1300],
          ["L", "L", "C", "C", "C", "C"], rows,
          "Cross validation accuracy is the mean ± SD over the five folds of table {tab:cv}. The indicator is a binary input that marks a missing nst. With missing values kept, XGBoost and LightGBM route missing values in each split themselves. For the DNN with time ordered early stopping, the test columns give the mean ± SD over five seeds. All other values use the seed 42 and the settings of table {tab:models}.")

out.append("@H2 A.4. PCA and SMOTE")
rows = [["Model", "Accuracy, S1", "Accuracy, PCA", "Accuracy, SMOTE", "Accuracy, both", "Macro F1, S1", "Macro F1, PCA", "Macro F1, SMOTE", "Macro F1, both"]]
for m in ["LR", "DT", "RF", "XGB", "LGBM", "DNN"]:
    a = [PCA_[f"{arm}|{m}"]["acc"] for arm in ["RAW", "PCA", "SMOTE", "PCA_SMOTE"]]
    b = [PCA_[f"{arm}|{m}"]["f1_macro"] for arm in ["RAW", "PCA", "SMOTE", "PCA_SMOTE"]]
    rows.append([MN[m]] + [f2(x) for x in a] + [f2(x) for x in b])
P = PCA_["pca"]
table("pca2", "Separate effects of PCA and SMOTE on S1 (test period, percentages).", [1000] + [1000] * 8, ["L"] + ["C"] * 8, rows,
      f"S1: the scaled inputs with balanced class weights (table {{tab:test}}). PCA: standardized inputs projected on the {P['n_components']} principal components of the pipeline ({P['explained']:.2f}% of the variance), balanced class weights. SMOTE: standardized inputs oversampled with SMOTE, no class weights. Both: the pipeline of section 4.5 (table {{tab:pca}}). The components keep {P['magNst_variance_kept_pct']:.2f}% of the variance of magNst.")

out.append("@H2 A.5. Other thresholds and regression on magError")
rows = [["Thresholds", "Test shares, High, Medium, Low (%)", "Always High", "Lookup table", "Formula", "LightGBM S1", "LightGBM S3"]]
for k, r in THR.items():
    if k == "regression":
        continue
    lo, hi = k.split("/")
    rows.append([f"{lo} and {hi}", ", ".join(f2(x) for x in r["test_shares"])] +
                [f"{r[m]['acc']:.2f} / {r[m]['f1_macro']:.2f}" for m in ["MAJ", "LOOKUP", "FORMULA", "S1|LGBM", "S3|LGBM"]])
table("thr", "Test accuracy and macro F1 (accuracy / macro F1, percentages) for other pairs of thresholds.", [1250, 1550, 1240, 1240, 1240, 1240, 1240],
      ["L"] + ["C"] * 6, rows,
      "High means magError at most the first threshold and Low above the second. The pair 0.10 and 0.15 is the one of equation {eq:label}. Rules and LightGBM are fitted again for each pair, with the settings of table {tab:models}.")
RG = THR["regression"]
rows = [["Predictor of magError", "R²", "MAE", "RMSE", "Accuracy after grading", "Macro F1 after grading"]]
for k, lab in [("median", "Training median"), ("formula", "Formula c/√magNst"), ("LightGBM S1", "LightGBM regression, S1"), ("LightGBM S3", "LightGBM regression, S3")]:
    r = RG[k]
    rows.append([lab, neg(f4(r["r2"])), f4(r["mae"]), f4(r["rmse"]), f2(r["acc_after_grading"]), f2(r["f1_after_grading"])])
table("reg", "Regression on magError itself, test period.", [2400, 1100, 1200, 1200, 1550, 1550], ["L"] + ["C"] * 5, rows,
      "The LightGBM regressions use 500 trees, a learning rate of 0.05 and max_depth = 10. Grading applies equation {eq:label} to the predicted magError.")

out.append("@H2 A.6. Data cleaning and held out regions")
rows = [["Method", "Inputs", "Accuracy, main analysis", "Accuracy, cleaned", "Macro F1, main analysis", "Macro F1, cleaned"]]
for k in ["MAJ", "LOOKUP", "FORMULA"] + [f"{s}|{m}" for s in ["S1", "S3"] for m in ["LR", "DT", "RF", "XGB", "LGBM", "DNN"]]:
    mth, inp = method(k)
    rows.append([mth, inp, f2(T9[k]["acc"]), f2(CLEAN[k]["acc"]), f2(T9[k]["f1_macro"]), f2(CLEAN[k]["f1_macro"])])
table("clean", "Test results with the magnitude labels merged across letter case and the 11 events that are not earthquakes removed (percentages).",
      [1700, 1100, 1550, 1550, 1550, 1550], ["L", "L", "C", "C", "C", "C"], rows,
      f"The cleaned data have {CLEAN['n']:,} events and {CLEAN['magType_columns']} magnitude type columns instead of 13.")
SN = {"MAJ|None": "Always High", "LOOKUP|None": "Lookup table", "LGBM|S1": "LightGBM S1", "LGBM|S3": "LightGBM S3", "RF|S3": "RF S3"}
rows = [["Sector", "Test events", "Always High", "Lookup table", "LightGBM S1", "LightGBM S3", "RF S3"]]
for r in SPAT["sectors"]:
    rows.append([r["sector"], fmtn(r["n_test"])] + [f"{r['held_out'][k]['acc']:.2f} ({r['all_regions'][k]['acc']:.2f})" for k in SN])
pl = SPAT["pooled"]
rows.append(["All sectors, accuracy", "22,082"] + [f"{pl[k]['held_out']['acc']:.2f} ({pl[k]['all_regions']['acc']:.2f})" for k in SN])
rows.append(["All sectors, macro F1", "22,082"] + [f"{pl[k]['held_out']['f1_macro']:.2f} ({pl[k]['all_regions']['f1_macro']:.2f})" for k in SN])
table("spatial", "Test accuracy and macro F1 when the longitude sector of the test events is left out of training, with the result of training on all sectors in parentheses (percentages).",
      [1900, 1000, 1150, 1250, 1250, 1250, 1200], ["L", "C", "C", "C", "C", "C", "C"], rows,
      "Each sector spans 72 degrees of longitude. Training uses the 2015 to 2022 events outside the sector, testing the 2023 to 2025 events inside it.")

block = "\n".join(out) + "\n"
txt = open(TXT, encoding="utf-8").read()
if "@APPENDIX" in txt:
    a = txt.index("@APPENDIX"); b = txt.index("@H1 References")
    txt = txt[:a] + block + txt[b:]
else:
    b = txt.index("@H1 References")
    txt = txt[:b] + block + txt[b:]
open(TXT, "w", encoding="utf-8").write(txt)
print("appendix lines", len(out), "tables", sum(1 for l in out if l.startswith("@TAB ")), "tune", bool(TUNE), "nst", bool(NST and DNNT))
