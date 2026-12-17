"""Check that /work/final/predict.py reproduces the development code path, WITHOUT reading labels:
runs predict.py on /data/validation and compares its CSV with scores computed by the development functions
(uint8 cache -> embed_people -> head -> standardise -> average) for the same networks."""
import sys, json, subprocess, os
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/work/src")
from common import *
import model as M
F = "/work/final"
subprocess.run([sys.executable, f"{F}/predict.py", "--data", "/data/validation", "--out", "/work/tmp/val_pred.csv"], check=True)
P = pd.read_csv("/work/tmp/val_pred.csv")
tasks = json.load(open(f"{F}/tasks.json")); spec = json.load(open(f"{F}/models.json"))
data = load_split("validation"); assert (P.pid.to_numpy() == data["pid"]).all()
tot = 0
for m in spec["models"]:
    net = M.build(m["kind"], m["kwargs"]).cuda(); net.load_state_dict(torch.load(f"{F}/{m['file']}", map_location="cuda")); net.eval()
    z = embed_people(net, data, np.arange(len(data["pid"])))
    with torch.no_grad():
        s = outputs_to_scores(net.head(z), tasks).double().cpu().numpy()
    tot = tot + m.get("weight", 1.0) * (s - np.asarray(m["score_mean"])) / np.asarray(m["score_std"])
a = P.iloc[:, 1:].to_numpy(); d = np.abs(a - tot)
cors = [np.corrcoef(a[:, j], tot[:, j])[0, 1] for j in range(a.shape[1])]
print(f"predict.py vs development path: max abs diff {d.max():.4f}, mean abs diff {d.mean():.5f} (scores have sd ~{a.std(0).mean():.2f}); min per-item correlation {min(cors):.6f}")
