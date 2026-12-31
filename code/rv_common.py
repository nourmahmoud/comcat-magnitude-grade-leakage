import os, math, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from scipy import stats
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 42
TRAIN_END = pd.Timestamp("2023-01-01", tz="UTC")
TEST_END = pd.Timestamp("2025-12-11", tz="UTC")
NUM = ["latitude", "longitude", "depth", "mag", "nst", "gap", "dmin", "rms", "horizontalError", "depthError", "magNst"]
ENG = ["Station_Coverage", "Rms_Inverse", "Abs_Latitude", "Mag_Station_Density", "Network_Quality",
       "Distance_Ratio", "Hour_sin", "Hour_cos", "Month_sin", "Month_cos"]
MW = ["mww", "mwr", "mwb"]
NSTX = ["nst", "Station_Coverage", "Mag_Station_Density", "Network_Quality"]
MODELS = ["LR", "DT", "RF", "XGB", "LGBM", "DNN"]
_env = lambda k: os.environ.get(k)
NJOBS = int(_env("RV_NJOBS")) if _env("RV_NJOBS") else None
SPE = int(_env("RV_SPE") or 1)


def label(e, lo=0.10, hi=0.15):
    return np.where(e <= lo, 0, np.where(e <= hi, 1, 2))


def load_raw(csv):
    raw = pd.read_csv(csv)
    raw["time"] = pd.to_datetime(raw["time"], utc=True, format="ISO8601")
    raw = raw[raw["time"] < TEST_END].sort_values("time").reset_index(drop=True)
    raw["year"] = raw["time"].dt.year
    return raw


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


def c_fit(N, e):
    xx = 1 / np.sqrt(np.clip(N, 1, None))
    return float(np.sum(xx * e) / np.sum(xx * xx))


_TF = None


def _tf():
    global _TF
    if _TF is None:
        import tensorflow as tf
        if _env("RV_TF_THREADS"):
            tf.config.threading.set_intra_op_parallelism_threads(int(_env("RV_TF_THREADS")))
            tf.config.threading.set_inter_op_parallelism_threads(2)
        _TF = tf
    return _TF


def dnn_build(n_in, seed, units=(64, 32, 16), dropout=0.4):
    tf = _tf()
    from tensorflow.keras import layers, regularizers
    tf.keras.utils.set_random_seed(seed)
    inp = layers.Input(shape=(n_in,)); x = inp
    for u in units:
        x = layers.Dense(u, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x); x = layers.Dropout(dropout)(x)
    m = tf.keras.Model(inp, layers.Dense(3, activation="softmax")(x))
    m.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"],
              steps_per_execution=SPE)
    return m


def _cw(y):
    cls = np.unique(y)
    return {int(k): float(w) for k, w in zip(cls, compute_class_weight("balanced", classes=cls, y=y))}


def dnn_random(A, ya, B, seed=SEED, cw=True, smote=False, units=(64, 32, 16), dropout=0.4):
    tf = _tf()
    m = dnn_build(A.shape[1], seed, units, dropout)
    At, Av, yt, yv = train_test_split(A, ya, test_size=0.2, stratify=ya, random_state=seed)
    if smote:
        At, yt = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(At, yt)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    hist = m.fit(At, yt, validation_data=(Av, yv), epochs=100, batch_size=64, callbacks=[es],
                 class_weight=_cw(ya) if cw else None, verbose=0)
    return m.predict(B, verbose=0).argmax(1), {"epochs": len(hist.history["loss"]), "params": int(m.count_params())}


def dnn_temporal(A, ya, B, seed=SEED, units=(64, 32, 16), dropout=0.4, refit=True):
    tf = _tf()
    k = int(round(len(ya) * 0.8))
    m = dnn_build(A.shape[1], seed, units, dropout)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    hist = m.fit(A[:k], ya[:k], validation_data=(A[k:], ya[k:]), epochs=100, batch_size=64, callbacks=[es],
                 class_weight=_cw(ya[:k]), verbose=0)
    best = int(np.argmin(hist.history["val_loss"])) + 1
    pv = m.predict(A[k:], verbose=0).argmax(1)
    info = {"best_epoch": best, "val_f1_macro": round(f1_score(ya[k:], pv, average="macro") * 100, 2),
            "val_acc": round(accuracy_score(ya[k:], pv) * 100, 2)}
    if not refit:
        return m.predict(B, verbose=0).argmax(1), info
    m2 = dnn_build(A.shape[1], seed, units, dropout)
    m2.fit(A, ya, epochs=best, batch_size=64, class_weight=_cw(ya), verbose=0)
    return m2.predict(B, verbose=0).argmax(1), info


def make_model(name, seed=SEED, cw=True, hp=None):
    hp = hp or {}
    bal = "balanced" if cw else None
    if name == "LR":
        return LogisticRegression(max_iter=1000, C=hp.get("C", 1.0), penalty="l2", solver="liblinear", class_weight=bal, random_state=seed)
    if name == "DT":
        return DecisionTreeClassifier(max_depth=hp.get("max_depth", 10), min_samples_split=2, class_weight=bal, random_state=seed)
    if name == "RF":
        return RandomForestClassifier(n_estimators=hp.get("n_estimators", 100), max_depth=hp.get("max_depth", 10), min_samples_split=2,
                                      min_samples_leaf=hp.get("min_samples_leaf", 1), class_weight=bal, random_state=seed,
                                      n_jobs=NJOBS if NJOBS else -1)
    if name == "XGB":
        kw = {"early_stopping_rounds": hp["esr"]} if "esr" in hp else {}
        return XGBClassifier(n_estimators=hp.get("n_estimators", 100), learning_rate=hp.get("learning_rate", 0.01),
                             max_depth=hp.get("max_depth", 10), eval_metric="mlogloss", tree_method="gpu_hist", random_state=seed, **kw)
    if name == "LGBM":
        return LGBMClassifier(n_estimators=hp.get("n_estimators", 100), learning_rate=hp.get("learning_rate", 0.01),
                              max_depth=hp.get("max_depth", 10), num_leaves=hp.get("num_leaves", 31), class_weight=bal,
                              random_state=seed, verbose=-1, n_jobs=NJOBS)
    raise ValueError(name)


def fit_predict(name, A, ya, B, seed=SEED, cw=True, hp=None, es="random"):
    t0 = time.time()
    hp = dict(hp or {})
    if name == "DNN":
        if es == "random":
            p, info = dnn_random(A, ya, B, seed, cw=cw, **hp)
        else:
            p, info = dnn_temporal(A, ya, B, seed, **hp)
        return p, time.time() - t0, info
    m = make_model(name, seed, cw, hp)
    if name == "XGB":
        m.fit(A, ya, sample_weight=compute_sample_weight("balanced", ya) if cw else None)
    else:
        m.fit(A, ya)
    return np.asarray(m.predict(B)).astype(int).ravel(), time.time() - t0, {}


class Ctx:
    def __init__(self, raw, lo=0.10, hi=0.15, merge_case=False, drop_non_eq=False):
        self.lo, self.hi = lo, hi
        df = raw.dropna(subset=["magError"]).copy()
        if drop_non_eq:
            df = df[df["type"] == "earthquake"]
        if merge_case:
            df["magType"] = df["magType"].str.lower()
        df["y"] = label(df["magError"].values, lo, hi)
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
        X["nst_missing"] = df["nst"].isna().astype(int).values
        self.df, self.X, self.y = df, X, df["y"].values
        OHC = list(OH.columns)
        S1 = NUM + ENG + OHC
        S2 = [c for c in NUM + ENG if c not in ("magNst", "Network_Quality")]
        S3 = [c for c in NUM + ENG if c not in ("magNst", "Network_Quality", "nst", "Station_Coverage", "Mag_Station_Density")]
        self.SETS = {"S1": S1, "S2": S2, "S3": S3, "S4": ["magNst"] + OHC,
                     "S1+ind": S1 + ["nst_missing"], "S2+ind": S2 + ["nst_missing"],
                     "S1n": [c for c in S1 if c not in NSTX]}
        self.tr_idx = np.where((df["time"] < TRAIN_END).values)[0]
        self.te_idx = np.where((df["time"] >= TRAIN_END).values)[0]
        self.cell = (df["magType"].astype(str) + "|" + df["magNst"].astype(int).astype(str)).values
        self.mtype = df["magType"].astype(str).values

    def prep(self, a, b, cols, impute=True):
        cont = [c for c in cols if c in NUM + ENG]
        A, B = self.X.iloc[a][cols].copy(), self.X.iloc[b][cols].copy()
        if cont:
            sc = RobustScaler().fit(A[cont])
            A[cont], B[cont] = sc.transform(A[cont]), sc.transform(B[cont])
            if impute:
                A[cont], B[cont] = np.nan_to_num(A[cont].values, nan=0.0), np.nan_to_num(B[cont].values, nan=0.0)
        return A.values.astype("float32"), B.values.astype("float32")

    def rule(self, name, a, b):
        y, df = self.y, self.df
        ya = y[a]
        if name == "MAJ":
            return np.full(len(b), np.bincount(ya).argmax())
        if name == "LOOKUP":
            tab = pd.Series(ya, index=self.cell[a]).groupby(level=0).agg(lambda s: s.value_counts().idxmax())
            fb = pd.Series(ya, index=self.mtype[a]).groupby(level=0).agg(lambda s: s.value_counts().idxmax())
            p = pd.Series(self.cell[b]).map(tab).fillna(pd.Series(self.mtype[b]).map(fb)).fillna(0)
            return p.astype(int).values
        if name == "FORMULA":
            sub = df.iloc[a]
            cs = {}
            for t, s in sub.groupby("magType"):
                xx = 1 / np.sqrt(s["magNst"].clip(lower=1).values)
                cs[t] = float(np.sum(xx * s["magError"].values) / np.sum(xx * xx))
            c = pd.Series(self.mtype[b]).map(cs).fillna(cs.get("mb", 0.557)).values
            est = c / np.sqrt(df.iloc[b]["magNst"].clip(lower=1).values)
            return label(est, self.lo, self.hi)
        raise ValueError(name)

    def learned(self, name, a, b, set_name, seed=SEED, impute=True, cw=True, hp=None, es="random"):
        A, B = self.prep(a, b, self.SETS[set_name], impute)
        return fit_predict(name, A, self.y[a], B, seed, cw, hp, es)

    def folds(self):
        tss = TimeSeriesSplit(n_splits=5)
        return [(self.tr_idx[a], self.tr_idx[b]) for a, b in tss.split(self.tr_idx)]
