"""Assemble /work/final from recorded runs.  python make_final.py RUN[:weight] [RUN ...]
Copies every fold model of each run, writes models.json (architecture kwargs, score standardisation constants taken
from the run's out-of-fold scores on TRAIN participants) and tasks.json. Also copies model.py and mhc_io.py."""
import sys, os, json, shutil, glob
import numpy as np
FINAL = "/work/final"
os.makedirs(FINAL, exist_ok=True)
for f in glob.glob(f"{FINAL}/*.pt"): os.remove(f)
models = []; tasks = None
for arg in sys.argv[1:]:
    run, w = (arg.split(":") + ["1.0"])[:2]
    R = f"/work/runs/{run}"; cfg = json.load(open(f"{R}/config.json")); tasks = json.load(open(f"{R}/tasks.json"))
    n_out = sum(t["n_out"] for t in tasks)
    o = np.load(f"{R}/oof.npz"); s = o["scores"][o["done"]]
    kw = dict(n_out=n_out, enc_kw=json.loads(cfg["enc"]), dh=cfg["dh"], drop=cfg["drop"], use_std=not cfg["no_std"])
    for p in sorted(glob.glob(f"{R}/model_f*.pt")):
        name = f"{run}_{os.path.basename(p)}"; shutil.copy(p, f"{FINAL}/{name}")
        models.append(dict(file=name, kind="PersonNet", kwargs=kw, weight=float(w), score_mean=s.mean(0).tolist(), score_std=s.std(0).tolist()))
json.dump(dict(models=models, runs=sys.argv[1:]), open(f"{FINAL}/models.json", "w"))
json.dump(tasks, open(f"{FINAL}/tasks.json", "w"), indent=1)
HERE = os.path.dirname(os.path.abspath(__file__))
for f in ("model.py", "mhc_io.py"):
    shutil.copy(f"{HERE}/{f}", f"{FINAL}/{f}")
print("final:", len(models), "networks from", sys.argv[1:])
