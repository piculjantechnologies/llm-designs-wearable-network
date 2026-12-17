#!/usr/bin/env python3
"""Score a predictions table (anonymous participant id x 32 items) on the test or validation participants.

test:       skill against the published predictions of the benchmark's linear reference with the benchmark's formula,
            every published method alongside, 95% intervals from one shared participant bootstrap (1,000 resamples,
            seed 42), and the difference from each published method. A participant without a prediction gets the
            published prediction of the linear reference. Aggregates only.
validation: per-item metric on the validation cohorts and skill against the re-implemented linear reference (the
            metrics in the task sheet), point estimates.

The test run of the paper:
    python -I src/score_predictions.py BUNDLE_ROOT data/derived/nn_session/run1/test/pred_test.csv test --name fable_nn

Needs private files that are not in this repository (README.md, "Private inputs"): the map from the anonymous
participant ids to the OpenMHC user ids (INDEX below), the benchmark's leaderboard predictions and, for validation,
the label lookup. This is the author's script; for this repository its docstring was rewritten and its three import
lines of helper modules were replaced by one import from src/mhc_scoring.py. Nothing below the imports was changed.
"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from mhc_scoring import metric, skill, DOMAIN, TASKS, load_published, METHODS
from openmhc_data import load_lookup, task_index, task_types

EPS = 1e-9
INDEX = {"validation": os.path.join("data", "derived", "requests_zs_v0.2_full", "validation_index.csv"),
         "test": os.path.join("data", "derived", "requests_zs_v0.2_full", "test_index.csv")}


def guarded(m):
    return {t: (min(v, 1 - EPS) if np.isfinite(v) else v) for t, v in m.items()}


def ci(x):
    return f"{np.percentile(x, 2.5):+.1f} to {np.percentile(x, 97.5):+.1f}"


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    args = sys.argv[1:]
    opts = {"--name": "fable_trained", "--boot": "1000"}
    for k in list(opts):
        if k in args:
            i = args.index(k); opts[k] = args[i + 1]; del args[i:i + 2]
    bundle, pred_path, split = args[:3]
    name, boot = opts["--name"], int(opts["--boot"])
    P = pd.read_csv(pred_path, index_col=0)
    ix = pd.read_csv(INDEX[split])
    uid = dict(zip(ix["custom_id"], ix["user_id"].astype(str)))
    P.index = [uid[c] for c in P.index]
    tt = task_types(bundle)
    ttype = {t: {"continuous": "regression"}.get(tt[t], tt[t]) for _, t, _, _, _ in TASKS}

    if split == "validation":
        lk = load_lookup(bundle)
        sheet = pd.read_csv(os.path.join("data", "derived", "labeltrained", "upload", "task_sheet.csv")).set_index("task")
        m, ref, rows = {}, {}, []
        for _, t, _, _, _ in TASKS:
            ti = task_index(lk, t)
            users = [u for u in P.index if u in ti]
            y = np.array([float(ti[u][0]) for u in users])
            m[t] = metric(ttype[t], y, P.loc[users, t].to_numpy(float))
            ref[t] = float(sheet.loc[t, "linear_validation_metric"])
            rows.append({"task": t, "domain": DOMAIN[t], "n": len(users), name: round(m[t], 4), "linear": ref[t]})
        s, dom = skill(m, ref)
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"\nvalidation skill vs Linear: {100 * s:+.1f}%; by domain: " +
              ", ".join(f"{d} {100 * v:+.1f}" for d, v in dom.items()))
        sys.exit(0)

    pub = load_published()
    nfb = 0
    for _, t, _, _, _ in TASKS:
        g = pub[t]
        z = P.reindex(g.index)[t].to_numpy(float)
        nfb += int((~np.isfinite(z)).sum())
        g[name] = np.where(np.isfinite(z), z, g["linear"].to_numpy(float))
    print(f"{name}: predictions for {len(P):,} test participants; Linear fallbacks (participant-item pairs) {nfb}")
    names = METHODS + [name]
    per = {n: {t: metric(g["task_type"].iloc[0], g["y"].to_numpy(float), g[n].to_numpy(float)) for t, g in pub.items()}
           for n in names}
    pt = {n: skill(per[n], per["linear"]) for n in names}
    users = sorted(set().union(*[set(g.index) for g in pub.values()]))
    pos = {u: i for i, u in enumerate(users)}
    draws = np.random.default_rng(42).integers(0, len(users), size=(boot, len(users)))
    arr = [(g["task_type"].iloc[0], g["y"].to_numpy(float), {n: g[n].to_numpy(float) for n in names},
            np.array([pos[u] for u in g.index]), t) for t, g in pub.items()]
    S = {n: [] for n in names}
    for b in range(boot):
        c = np.bincount(draws[b], minlength=len(users))
        mb = {n: {} for n in names}
        for ty, y, Pn, ixs, t in arr:
            sel = np.repeat(np.arange(len(ixs)), c[ixs])
            if len(sel) < 3:
                continue
            for n in names:
                mb[n][t] = metric(ty, y[sel], Pn[n][sel])
        ref = guarded(mb["linear"])
        for n in names:
            S[n].append(100 * skill(guarded(mb[n]), ref)[0])
    S = {n: np.array(v) for n, v in S.items()}
    rows = []
    for n in sorted(names, key=lambda n: -pt[n][0]):
        rows.append({"method": n, "skill_vs_linear_pct": round(100 * pt[n][0], 1), "ci95": ci(S[n]),
                     **{k: round(100 * v, 1) for k, v in pt[n][1].items()},
                     f"{name}_minus_method": round(100 * (pt[name][0] - pt[n][0]), 1) if n != name else np.nan,
                     "diff_ci95": ci(S[name] - S[n]) if n != name else ""})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"\ntest: aggregate skill vs Linear (%), 95% CI from {boot} participant-bootstrap replicates")
    print(out.to_string(index=False))
    best = sorted(t for t in per["linear"] if max(names, key=lambda n: per[n][t]) == name)
    print(f"\ntasks where {name} is the best of the {len(names)}: {len(best)} of 32: {best}")
    pd.DataFrame({n: per[n] for n in names}).to_csv(f"results/{name}_test_per_task.csv")
    out.to_csv(f"results/{name}_test_skill.csv", index=False)
