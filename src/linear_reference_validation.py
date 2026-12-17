#!/usr/bin/env python3
"""Recompute the validation metrics of the linear reference that the task sheet gives (column linear_validation_metric).

The harness and the LLM computed validation skill against these values. In the study they came from an earlier
comparison script of the author, which is not part of the public repository; it used the functions of
src/linear_baseline.py on the same cohorts. This script fits the benchmark's linear model on the training
participants with those functions, scores it on the validation participants (participants of the split with a label
and at least one eligible day, as on test) and compares the result with the task sheet, to its four decimals.

Prints aggregates only: the number of tasks, of equal cohort sizes, and the largest difference. Exit status 0 when
every value and cohort size agrees. Needs the private inputs of README.md.
Usage (from the project root): python -I src/linear_reference_validation.py BUNDLE_ROOT SENSOR_ROOT
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from linear_baseline import DEMO, EXCL, demo_table, fit_predict, score, sensor_features
from openmhc_data import load_split, task_types, load_lookup, task_index, day_features

bundle, sensor = sys.argv[1], sys.argv[2]
split, tt, lookup = load_split(bundle), task_types(bundle), load_lookup(bundle)
version = json.load(open(os.path.join(bundle, "dataset_version.json")))["version"]
keys, F = day_features(sensor, cache_path=os.path.join("data", "derived", f"day_features_{version}.npz"))
row_of = {k: i for i, k in enumerate(zip(keys["user_id"].astype(str), keys["date"].astype(str)))}
demo = demo_table(lookup)
sheet = pd.read_csv(os.path.join("data", "derived", "nn_session", "info", "task_sheet.csv")).set_index("task")
diff, same_cohort = {}, 0
for task in sheet.index:
    ttype = {"continuous": "regression"}.get(tt[task], tt[task])
    idx = task_index(lookup, task)
    kept = [c for c in DEMO if c != task and c not in EXCL.get(task, [])]
    data = {}
    for s in ("train", "validation"):
        users = sorted(u for u in split[s] if u in idx)
        S = np.stack([sensor_features(F, [row_of[(u, str(d))] for d in idx[u][1]]) for u in users])
        D = demo.loc[users, kept].to_numpy() if kept else np.zeros((len(users), 0))
        data[s] = (np.nan_to_num(np.hstack([S, D])), np.array([idx[u][0] for u in users], dtype=float))
    m = score(ttype, data["validation"][1], fit_predict(ttype, *data["train"], data["validation"][0]))
    diff[task] = abs(round(float(m), 4) - float(sheet.loc[task, "linear_validation_metric"]))
    same_cohort += len(data["validation"][1]) == int(sheet.loc[task, "n_validation_in_linear_reference"])
worst = max(diff.values())
print(f"{len(diff)} tasks; validation cohort sizes equal to the task sheet's: {same_cohort}; "
      f"largest difference from the task sheet after rounding to four decimals: {worst:.4f}")
sys.exit(0 if worst < 5e-5 and same_cohort == len(diff) else 1)
