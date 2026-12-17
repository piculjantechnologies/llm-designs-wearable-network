"""python cvscore.py RUN[,RUN...] [--folds 0,1] [--items]  : CV skill of the (averaged, standardised) out-of-fold scores."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/work/src")
from common import *
tasks = make_tasks(); ppl = pd.read_parquet("/data/train/people.parquet"); lab = pd.read_parquet("/data/train/labels.parquet")
pids = ppl.pid.to_numpy(); folds = pd.read_csv(f"{CACHE}/folds.csv").set_index("pid").loc[list(pids), "fold"].to_numpy()
fs = [int(x) for x in sys.argv[sys.argv.index("--folds") + 1].split(",")] if "--folds" in sys.argv else [0, 1, 2, 3, 4]
sel = np.isin(folds, fs)
if "--maxdays" in sys.argv:
    sel &= ppl.n_days.to_numpy() <= int(sys.argv[sys.argv.index("--maxdays") + 1])
for arg in sys.argv[1:]:
    if arg.startswith("--") or arg[0].isdigit(): continue
    if not arg[0].isalpha(): continue
    Z = []
    for r in arg.split(","):
        o = np.load(f"/work/runs/{r}/oof.npz"); s = o["scores"]; d = o["done"]
        assert d[sel].all(), f"{r} lacks folds"
        Z.append((s - s[d].mean(0)) / s[d].std(0))
    res = score_people(np.mean(Z, 0)[sel], pids[sel], lab, tasks)
    print(f"{arg[:60]:60s} folds {fs}: {short(res)}")
    if "--items" in sys.argv: print("   " + " ".join(f"{r['task'][:8]}={r['metric']:.3f}" for r in res["items"]))
