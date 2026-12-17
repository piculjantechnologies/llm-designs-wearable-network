#!/usr/bin/env python3
"""Re-implementation of the OpenMHC "linear" baseline on the local XS copy (official code read, not run).

Per participant: for each eligible day, NaN-aware mean and SD of each of the 19 channels over its 24 hours
(missing hours = NaN), then a plain mean over days -> 38 features; demographics (age, BiologicalSex, BMI_values,
first non-sentinel value per user from the lookup, missing -> 0.0) appended minus the per-task exclusions
(task_feature_exclusions.json); NaN -> 0. Probe: StandardScaler with clipping at +-10 SD, then
LogisticRegression(liblinear, C=1, class_weight=balanced) for binary, the K-1 Frank & Hall logistic decomposition
for ordinal (argmax level), OLS for regression. Fit on the train split only, scored on the test split.

Also runs two variants that show where the signal comes from: demographics only, and sensors only.

Prints aggregate metrics only. Writes results/linear_baseline_<version>.csv (version from dataset_version.json).
Usage: .venv/bin/python -I src/linear_baseline.py BUNDLE_ROOT SENSOR_ROOT
"""
import json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from openmhc_data import load_split, task_types, load_lookup, task_index, day_features

DEMO = ["age", "BiologicalSex", "BMI_values"]
EXCL = {"BMI_categories": ["age", "BiologicalSex", "BMI_values"], "BMI_values": ["age", "BiologicalSex", "BMI_categories"],
        "age": ["BiologicalSex", "BMI_values"], "BiologicalSex": ["age", "BMI_values"],
        "framingham_risk": ["age", "BiologicalSex", "BMI_values"],
        "WeightKilograms": ["age", "BiologicalSex", "BMI_values"]}  # data/labels/task_feature_exclusions.json
LR = dict(max_iter=4000, class_weight="balanced", C=1.0, solver="liblinear", random_state=42)


class ClipScaler(StandardScaler):
    def transform(self, X, copy=None):
        return np.clip(super().transform(X, copy=copy), -10, 10)


class Ordinal:
    def fit(self, X, y):
        self.levels = np.sort(np.unique(y))
        self.clfs = [LogisticRegression(**LR).fit(X, (y > l).astype(int)) for l in self.levels[:-1]]
        return self

    def predict(self, X):
        t = np.column_stack([c.predict_proba(X)[:, 1] for c in self.clfs])
        p = np.zeros((len(X), len(self.levels)))
        p[:, 0] = 1 - t[:, 0]
        for i in range(1, len(self.levels) - 1):
            p[:, i] = t[:, i - 1] - t[:, i]
        p[:, -1] = t[:, -1]
        return p.argmax(1)


def sensor_features(F, rows):
    return F[rows].mean(0)  # plain mean over eligible days of the per-day 38 features, as in the official code


def demo_table(lookup):
    df = lookup[["user_id"] + DEMO].copy()
    for c in DEMO:
        df[c] = df[c].astype(float).where(df[c].astype(float) != -1.0)
    return df.groupby("user_id")[DEMO].first().fillna(0.0)


def fit_predict(ttype, Xtr, ytr, Xte):
    if ttype == "binary":
        m = make_pipeline(ClipScaler(), LogisticRegression(**LR)).fit(Xtr, ytr.astype(int))
        return m.predict_proba(Xte)[:, 1]
    if ttype == "ordinal":
        sc = ClipScaler().fit(Xtr)
        return Ordinal().fit(sc.transform(Xtr), ytr.astype(int)).predict(sc.transform(Xte)).astype(float)
    m = make_pipeline(ClipScaler(), LinearRegression()).fit(Xtr, ytr)
    return m.predict(Xte)


def score(ttype, y, p):
    if ttype == "binary":
        return average_precision_score(y.astype(int), p) if len(np.unique(y)) > 1 else np.nan
    if np.std(p) == 0 or np.std(y) == 0:
        return np.nan
    return spearmanr(y, p)[0] if ttype == "ordinal" else pearsonr(y, p)[0]


if __name__ == "__main__":
    bundle, sensor = sys.argv[1], sys.argv[2]
    split, tt, lookup = load_split(bundle), task_types(bundle), load_lookup(bundle)
    version = json.load(open(os.path.join(bundle, "dataset_version.json")))["version"]
    keys, F = day_features(sensor, cache_path=os.path.join("data", "derived", f"day_features_{version}.npz"))
    row_of = {k: i for i, k in enumerate(zip(keys["user_id"].astype(str), keys["date"].astype(str)))}
    demo = demo_table(lookup)
    out = []
    for task, lt in tt.items():
        ttype = {"continuous": "regression"}.get(lt, lt)
        idx = task_index(lookup, task)
        kept = [c for c in DEMO if c != task and c not in EXCL.get(task, [])]
        res = {"task": task, "type": ttype}
        data = {}
        for s in ("train", "test"):
            users = sorted(u for u in split[s] if u in idx)
            S = np.stack([sensor_features(F, [row_of[(u, str(d))] for d in idx[u][1]]) for u in users])
            D = demo.loc[users, kept].to_numpy() if kept else np.zeros((len(users), 0))
            data[s] = (S, D, np.array([idx[u][0] for u in users], dtype=float))
        res["n_train"], res["n_test"] = len(data["train"][2]), len(data["test"][2])
        yte = data["test"][2]
        res["test_pos_or_sd"] = (f"{int(yte.sum())} pos" if ttype == "binary" else f"sd {yte.std():.3g}")
        for name, f in (("linear", lambda S, D: np.hstack([S, D])), ("demo_only", lambda S, D: D),
                        ("sensor_only", lambda S, D: S)):
            Xtr = np.nan_to_num(f(*data["train"][:2])); Xte = np.nan_to_num(f(*data["test"][:2]))
            if Xtr.shape[1] == 0 or len(np.unique(data["train"][2])) < 2:
                res[name] = np.nan; continue
            try:
                res[name] = score(ttype, yte, fit_predict(ttype, Xtr, data["train"][2], Xte))
            except ValueError:
                res[name] = np.nan
        out.append(res)
    df = pd.DataFrame(out)
    os.makedirs("results", exist_ok=True)
    df.to_csv(f"results/linear_baseline_{version}.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
