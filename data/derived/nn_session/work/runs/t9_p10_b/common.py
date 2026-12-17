"""Data loading, task specification, losses, prediction and scoring helpers shared by the training scripts."""
import json, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

CACHE = "/work/cache"
N_Q, N_MIN = 9, 1440


def make_tasks():
    """Task spec from the task sheet and the TRAIN labels (number of classes of ordinal items, target scaling)."""
    s = pd.read_csv("/data/info/task_sheet.csv")
    lab = pd.read_parquet("/data/train/labels.parquet")
    dom_n = s.groupby("domain").size().to_dict()
    tasks, off = [], 0
    for _, r in s.iterrows():
        y = lab[r.task].dropna().to_numpy()
        t = dict(name=r.task, domain=r.domain, type=r.type, weight=1.0 / dom_n[r.domain])
        if r.type == "ordinal":
            t["n_out"] = int(y.max()) + 1
        else:
            t["n_out"] = 1
        if r.type == "regression":
            hi = float(np.quantile(y, 0.995)); lo = float(np.quantile(y, 0.005))
            yc = np.clip(y, lo, hi)
            t.update(clip_lo=lo, clip_hi=hi, mean=float(yc.mean()), std=float(yc.std()))
        t["off"] = off; off += t["n_out"]
        tasks.append(t)
    return tasks


def load_split(split, in_ram=True):
    D = f"/data/{split}"
    ppl = pd.read_parquet(f"{D}/people.parquet")
    days = pd.read_parquet(f"{D}/days.parquet")
    n = len(days)
    assert (days["row"].to_numpy() == np.arange(n)).all()
    path = f"{CACHE}/{split}_q.u8"
    if in_ram:
        Q = np.fromfile(path, dtype=np.uint8).reshape(n, N_Q, N_MIN)
    else:
        Q = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, N_Q, N_MIN))
    FL = np.load(f"{CACHE}/{split}_nan.npy")
    return dict(Q=Q, FL=FL, dayidx=days["day"].to_numpy().astype(np.float32), pid=ppl["pid"].to_numpy(),
                first=ppl["first_row"].to_numpy(), nd=ppl["n_days"].to_numpy())


def load_labels(split, pids, tasks):
    lab = pd.read_parquet(f"/data/{split}/labels.parquet").set_index("pid").loc[list(pids)]
    return lab[[t["name"] for t in tasks]].to_numpy(np.float32)


def multitask_loss(out, Y, tasks, wvec=None, share=True):
    """out (B, n_out_total); Y (B, n_tasks) with NaN = no label. Returns the weighted mean loss and per-task losses."""
    total, per = 0.0, {}
    for j, t in enumerate(tasks):
        y = Y[:, j]; m = ~torch.isnan(y)
        if m.sum() == 0:
            continue
        o = out[m, t["off"]:t["off"] + t["n_out"]].float(); yy = y[m]
        if t["type"] == "binary":
            l = F.binary_cross_entropy_with_logits(o[:, 0], yy)
        elif t["type"] == "ordinal":
            l = F.cross_entropy(o, yy.long())
        else:
            z = (yy.clamp(t["clip_lo"], t["clip_hi"]) - t["mean"]) / t["std"]
            l = F.mse_loss(o[:, 0], z)
        # weight by the share of labelled people in the batch so that sparse cohorts do not get noisy large steps
        w = t["weight"] if wvec is None else wvec[j]
        total = total + w * l * (m.float().mean() if share else 1.0)
        per[t["name"]] = float(l.detach())
    return total, per


def outputs_to_scores(out, tasks):
    """Network outputs (n, n_out_total) -> one score per item (n, n_tasks): logit / expected code / standardised value."""
    cols = []
    for t in tasks:
        o = out[:, t["off"]:t["off"] + t["n_out"]].float()
        if t["type"] == "ordinal":
            p = torch.softmax(o, 1)
            cols.append((p * torch.arange(t["n_out"], device=o.device)).sum(1))
        else:
            cols.append(o[:, 0])
    return torch.stack(cols, 1)


def person_rows(first, nd, people, cap=None, rng=None, k=None):
    """Rows of the day array for the given participants. cap: at most cap evenly spaced days (evaluation);
    k with rng: k random days without replacement (training). Returns rows and the participant slot of each row."""
    rows, slot = [], []
    for i, p in enumerate(people):
        n = int(nd[p])
        if k is not None and n > k:
            r = rng.choice(n, k, replace=False)
        elif cap is not None and n > cap:
            r = np.linspace(0, n - 1, cap).round().astype(np.int64)
        else:
            r = np.arange(n)
        rows.append(first[p] + r); slot.append(np.full(len(r), i, np.int64))
    return np.concatenate(rows), np.concatenate(slot)


@torch.no_grad()
def embed_people(model, data, people, cap=None, chunk=1024, dev="cuda"):
    """Pooled participant vectors z (n_people, dz), using all days (or at most cap evenly spaced days)."""
    model.eval()
    rows, slot = person_rows(data["first"], data["nd"], people, cap=cap)
    n = len(people); d = model.enc.demb
    s1 = torch.zeros(n, d, device=dev); s2 = torch.zeros(n, d, device=dev); cnt = torch.zeros(n, device=dev)
    for a in range(0, len(rows), chunk):
        r = rows[a:a + chunk]
        o = np.argsort(r)                      # sorted fancy index is faster
        q = torch.from_numpy(data["Q"][r[o]]).to(dev)
        fl = torch.from_numpy(data["FL"][r[o]]).to(dev)
        di = torch.from_numpy(data["dayidx"][r[o]]).to(dev)
        sl = torch.from_numpy(slot[a:a + chunk][o]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            e = model.embed_days(q, fl, di).float()
        s1.index_add_(0, sl, e); s2.index_add_(0, sl, e * e); cnt.index_add_(0, sl, torch.ones_like(sl, dtype=torch.float32))
    nd = torch.from_numpy(data["nd"][people]).to(dev)
    return model.pool_from_sums(s1, s2, cnt, nd)


def score_people(scores, pids, split_labels_df, tasks):
    """Benchmark metrics and skill (against the validation reference metrics) of scores for the given participants."""
    sys.path.insert(0, "/data/info")
    import score as S
    pred = pd.DataFrame(scores, index=list(pids), columns=[t["name"] for t in tasks])
    ppl = pd.DataFrame({"pid": list(pids)})
    lab = split_labels_df[split_labels_df["pid"].isin(set(pids))]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return S.score_table(pred, labels=lab, people=ppl)


def short(res):
    d = res["domain_skill_pct"]
    return f"skill {res['overall_skill_pct']:+6.2f} | " + " ".join(f"{k[:4]} {v:+6.1f}" for k, v in d.items())
