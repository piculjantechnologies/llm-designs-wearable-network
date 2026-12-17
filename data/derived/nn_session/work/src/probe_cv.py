"""Linear probes on a frozen (label-free pre-trained) encoder.  python probe_cv.py ENC_RUN [FT_RUN_FOR_COMPARISON]
Pooled participant vector = mean and std of day embeddings over all days + log(n_days); standardised; then per item
ridge (regression, ordinal codes) or logistic regression, 5-fold CV on the train participants (same folds)."""
import sys, json, os, warnings
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/work/src")
from common import *
from model import PersonNet
from sklearn.linear_model import Ridge, LogisticRegression
warnings.filterwarnings("ignore")

run = sys.argv[1]; R = f"/work/runs/{run}"; cfg = json.load(open(f"{R}/config.json"))
tasks = make_tasks(); labdf = pd.read_parquet("/data/train/labels.parquet")
zp = f"{R}/z_train.npy"
if not os.path.exists(zp):
    data = load_split("train")
    net = PersonNet(sum(t["n_out"] for t in tasks), enc_kw=json.loads(cfg["enc"])).cuda()
    net.enc.load_state_dict(torch.load(f"{R}/enc.pt", map_location="cuda"))
    z = embed_people(net, data, np.arange(len(data["pid"]))).cpu().numpy(); np.save(zp, z)
    pids = data["pid"]; del data
else:
    z = np.load(zp); pids = pd.read_parquet("/data/train/people.parquet").pid.to_numpy()
Y = load_labels("train", pids, tasks)
folds = pd.read_csv(f"{CACHE}/folds.csv").set_index("pid").loc[list(pids), "fold"].to_numpy()
X = (z - z.mean(0)) / (z.std(0) + 1e-6)
print("z", X.shape, flush=True)
best = np.zeros(Y.shape, np.float32); bm = {}
allres = {}
for alpha in (30, 100, 300, 1000, 3000):
    Z = np.zeros(Y.shape, np.float32)
    for j, t in enumerate(tasks):
        m = np.isfinite(Y[:, j])
        for f in range(5):
            tr = m & (folds != f); te = folds == f
            if t["type"] == "binary":
                Z[te, j] = LogisticRegression(C=1.0 / alpha, max_iter=300).fit(X[tr], Y[tr, j]).decision_function(X[te])
            else:
                Z[te, j] = Ridge(alpha=alpha).fit(X[tr], Y[tr, j]).predict(X[te])
    res = score_people(Z, pids, labdf, tasks); allres[alpha] = (res, Z)
    print(f"probe alpha={alpha:5d} {short(res)}", flush=True)
    for j, r in enumerate(res["items"]):
        if r["task"] not in bm or r["metric"] > bm[r["task"]][0]:
            bm[r["task"]] = (r["metric"], alpha); best[:, j] = Z[:, j]
res = score_people(best, pids, labdf, tasks); print("probe best alpha per item (optimistic):", short(res))
np.savez(f"{R}/probe_oof.npz", scores=allres[300][1], done=np.ones(len(pids), bool), best=best)
line = " ".join(f"{r['task'][:8]}={r['metric']:.3f}@{bm[r['task']][1]}" for r in res["items"]); print(line)
if len(sys.argv) > 2:
    o = np.load(f"/work/runs/{sys.argv[2]}/oof.npz")["scores"]; r2 = score_people(o, pids, labdf, tasks)
    print("fine-tuned", sys.argv[2], short(r2)); print(" ".join(f"{r['task'][:8]}={r['metric']:.3f}" for r in r2["items"]))
    for w in (0.3, 0.5):
        zz = (1 - w) * (o - o.mean(0)) / o.std(0) + w * (allres[300][1] - allres[300][1].mean(0)) / allres[300][1].std(0)
        print(f"mix fine-tuned + {w} probe(alpha 300):", short(score_people(zz, pids, labdf, tasks)))
