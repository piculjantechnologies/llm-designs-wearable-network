"""How should a participant's days be combined at prediction time?  python eval_agg.py RUN
Uses the saved fold models of RUN on their held-out TRAIN participants and compares:
  all     : pool all days once (what training-time evaluation does)
  gN      : random groups of N days, head applied per group, scores averaged over groups (matches training with K=N)
  firstN  : only the first N days of the record;  lastN: only the last N days
"""
import sys, json, os
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/work/src")
from common import *
from model import PersonNet

run = sys.argv[1]; R = f"/work/runs/{run}"; cfg = json.load(open(f"{R}/config.json")); tasks = json.load(open(f"{R}/tasks.json"))
dev = "cuda"; data = load_split("train"); P = len(data["pid"]); labdf = pd.read_parquet("/data/train/labels.parquet")
folds = pd.read_csv(f"{CACHE}/folds.csv").set_index("pid").loc[list(data["pid"]), "fold"].to_numpy()
n_out = sum(t["n_out"] for t in tasks)
variants = ["all", "g3", "g6", "g12", "g30", "first7", "first30", "first100", "last30"]
out = {v: np.zeros((P, len(tasks)), np.float32) for v in variants}
rng = np.random.default_rng(0)
for f in range(5):
    model = PersonNet(n_out, enc_kw=json.loads(cfg["enc"]), dh=cfg["dh"], drop=cfg["drop"], use_std=not cfg["no_std"]).to(dev)
    model.load_state_dict(torch.load(f"{R}/model_f{f}.pt", map_location=dev)); model.eval()
    ho = np.where(folds == f)[0]
    rows, slot = person_rows(data["first"], data["nd"], ho)
    E = []
    with torch.no_grad():
        for a in range(0, len(rows), 1024):
            r = rows[a:a + 1024]
            with torch.autocast("cuda", dtype=torch.float16):
                E.append(model.embed_days(torch.from_numpy(data["Q"][r]).to(dev), torch.from_numpy(data["FL"][r]).to(dev),
                                          torch.from_numpy(data["dayidx"][r]).to(dev)).float())
        E = torch.cat(E); slot_t = torch.from_numpy(slot).to(dev); nd = torch.from_numpy(data["nd"][ho]).to(dev)
        pos = torch.from_numpy(rows - data["first"][ho][slot]).to(dev)          # day position within the record
        def pooled(mask, group):
            """group: (n_days,) long group id in [0, G); returns head scores per group."""
            G = int(group.max()) + 1
            e = E[mask]; g = group[mask]
            s1 = torch.zeros(G, E.shape[1], device=dev).index_add_(0, g, e); s2 = torch.zeros(G, E.shape[1], device=dev).index_add_(0, g, e * e)
            c = torch.zeros(G, device=dev).index_add_(0, g, torch.ones(len(g), device=dev))
            return s1, s2, c
        for v in variants:
            if v.startswith("g"):
                N = int(v[1:])
                # random order within participant, consecutive chunks of N -> groups; the last short group is merged
                key = torch.from_numpy(rng.random(len(rows))).to(dev) + slot_t
                order = torch.argsort(key); rank = torch.empty_like(order); rank[order] = torch.arange(len(rows), device=dev)
                start = torch.from_numpy(np.r_[0, np.cumsum(data["nd"][ho])[:-1]]).to(dev)
                within = rank - start[slot_t]
                ngrp = torch.clamp(nd // N, min=1)
                gi = torch.minimum(within // N, ngrp[slot_t] - 1)
                goff = torch.cumsum(ngrp, 0) - ngrp
                gid = goff[slot_t] + gi
                s1, s2, c = pooled(torch.ones(len(rows), dtype=torch.bool, device=dev), gid)
                gperson = torch.repeat_interleave(torch.arange(len(ho), device=dev), ngrp)
                sc = outputs_to_scores(model.head(model.pool_from_sums(s1, s2, c, nd[gperson])), tasks)
                agg = torch.zeros(len(ho), sc.shape[1], device=dev).index_add_(0, gperson, sc) / ngrp[:, None]
            else:
                if v == "all": m = torch.ones(len(rows), dtype=torch.bool, device=dev)
                elif v.startswith("first"): m = pos < int(v[5:])
                else: m = pos >= (nd[slot_t] - int(v[4:]))
                s1, s2, c = pooled(m, slot_t)
                agg = outputs_to_scores(model.head(model.pool_from_sums(s1, s2, c, nd)), tasks)
            out[v][ho] = agg.cpu().numpy()
for v in variants:
    res = score_people(out[v], data["pid"], labdf, tasks)
    print(f"{run} {v:9s} {short(res)}  age={res['items'][0]['metric']:.3f} sex={res['items'][1]['metric']:.3f} work={res['items'][27]['metric']:.3f}", flush=True)
