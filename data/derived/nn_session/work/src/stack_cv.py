"""Second-stage read-out ("stacking") on the networks' out-of-fold item scores, evaluated by cross-validation on the
TRAIN participants.  python stack_cv.py RUN [RUN ...]   (scores of the runs are standardised and averaged first)
For each item: ridge / logistic regression from all 32 network scores (+ optional extra columns) to the item's label.
The stacker's own folds are the same participant folds, so each participant's stacked score comes from a stacker
that never saw that participant's label (the first-stage score is already out-of-fold)."""
import sys, json, warnings
import numpy as np, pandas as pd
sys.path.insert(0, "/work/src")
from common import *
from sklearn.linear_model import Ridge, LogisticRegression
warnings.filterwarnings("ignore")


def stack_fit_predict(Xtr, ytr, Xte, ttype, alpha):
    if ttype == "binary":
        m = LogisticRegression(C=1.0 / alpha, max_iter=500)
        m.fit(Xtr, ytr); return m.decision_function(Xte)
    m = Ridge(alpha=alpha); m.fit(Xtr, ytr); return m.predict(Xte)


if __name__ == "__main__":
    tasks = make_tasks(); ppl = pd.read_parquet("/data/train/people.parquet"); lab = pd.read_parquet("/data/train/labels.parquet")
    pids = ppl.pid.to_numpy(); Y = load_labels("train", pids, tasks)
    folds = pd.read_csv(f"{CACHE}/folds.csv").set_index("pid").loc[list(pids), "fold"].to_numpy()
    S = [np.load(f"/work/runs/{r}/oof.npz")["scores"] for r in sys.argv[1:]]
    X = np.mean([(s - s.mean(0)) / s.std(0) for s in S], 0); X = (X - X.mean(0)) / X.std(0)
    base = score_people(X, pids, lab, tasks); print("raw ensemble      ", short(base))
    bm = {r["task"]: r["metric"] for r in base["items"]}
    for alpha in (3, 30, 300, 3000):
        Z = np.zeros_like(X)
        for j, t in enumerate(tasks):
            m = np.isfinite(Y[:, j])
            for f in range(5):
                tr = m & (folds != f); te = folds == f
                Z[te, j] = stack_fit_predict(X[tr], Y[tr, j], X[te], t["type"], alpha * tr.sum() / 2000)
        res = score_people(Z, pids, lab, tasks); print(f"stack alpha={alpha:5d}", short(res))
        mix = score_people(0.5 * X + 0.5 * (Z - Z.mean(0)) / Z.std(0), pids, lab, tasks); print(f"  50/50 with raw  ", short(mix))
        if alpha == 300:
            print("  item deltas (stack - raw):", " ".join(f"{r['task'][:8]}={r['metric'] - bm[r['task']]:+.3f}" for r in res["items"]))
