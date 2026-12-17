"""Predict the 32 OpenMHC items for every participant of a split.

python /work/final/predict.py --data DIR --out FILE.csv
DIR holds minutes.f32, days.parquet, people.parquet. Reads nothing else outside this folder. No labels are read.

Pipeline: the raw float32 minute array is read sequentially in chunks, re-coded to the compact uint8 minute code
(mhc_io.quantise, identical to training), and passed through every network of the ensemble (models.json). Each
network encodes each day, pools the day embeddings per participant (mean, std over all the participant's days),
and its heads give one score per item. Scores are averaged over networks (after rank-free standardisation with
constants stored at training time).
"""
import sys
sys.dont_write_bytecode = True
import argparse, json, os, time
os.environ.pop("MHC_ABL", None)      # ablation switch of model.featurise must be off
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mhc_io import quantise, N_CH, N_MIN
import model as M

CH = 384


def _work(a):
    path, lo, hi = a
    with open(path, "rb") as f:
        f.seek(lo * N_CH * N_MIN * 4)
        x = np.frombuffer(f.read((hi - lo) * N_CH * N_MIN * 4), dtype="<f4").reshape(hi - lo, N_CH, N_MIN)
    return quantise(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    nproc = max(1, min(4, (os.cpu_count() or 2) - 1))
    pool = Pool(nproc)            # reader/re-coder processes are forked before CUDA is initialised
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ppl = pd.read_parquet(f"{args.data}/people.parquet"); days = pd.read_parquet(f"{args.data}/days.parquet")
    n = len(days); P = len(ppl)
    days = days.sort_values("row"); assert (days["row"].to_numpy() == np.arange(n)).all()
    dayidx = days["day"].to_numpy().astype(np.float32)
    first = ppl["first_row"].to_numpy(); nd = ppl["n_days"].to_numpy()
    slot_of_row = np.full(n, -1, np.int64)
    for i in range(P):
        slot_of_row[first[i]:first[i] + nd[i]] = i
    assert (slot_of_row >= 0).all()
    tasks = json.load(open(f"{HERE}/tasks.json")); spec = json.load(open(f"{HERE}/models.json"))
    nets = []
    for m in spec["models"]:
        net = M.build(m["kind"], m["kwargs"]).to(dev)
        net.load_state_dict(torch.load(f"{HERE}/{m['file']}", map_location=dev)); net.eval()
        nets.append(net)
    acc = [net.new_acc(P, dev) for net in nets]
    jobs = [(f"{args.data}/minutes.f32", a, min(a + CH, n)) for a in range(0, n, CH)]
    with torch.no_grad():
        for (path, a, b), (q, fl) in zip(jobs, pool.imap(_work, jobs, chunksize=1)):
            q = torch.from_numpy(q).to(dev); fl = torch.from_numpy(fl).to(dev)
            di = torch.from_numpy(dayidx[a:b]).to(dev); sl = torch.from_numpy(slot_of_row[a:b]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                x, ctx = M.featurise(q, fl, di)          # identical input for every network
                for net, ac in zip(nets, acc):
                    net.accumulate_feat(ac, x, ctx, sl)
    pool.close(); pool.join()
    nd_t = torch.from_numpy(np.array(nd)).to(dev)
    tot = np.zeros((P, len(tasks)), np.float64)
    with torch.no_grad():
        for net, ac, m in zip(nets, acc, spec["models"]):
            s = net.scores_from_acc(ac, nd_t, tasks).double().cpu().numpy()
            s = (s - np.asarray(m["score_mean"])) / np.asarray(m["score_std"])     # constants from training participants
            tot += m.get("weight", 1.0) * s
    tot = np.nan_to_num(tot, nan=0.0, posinf=0.0, neginf=0.0)
    out = pd.DataFrame(tot, columns=[t["name"] for t in tasks]); out.insert(0, "pid", ppl["pid"].to_numpy())
    out.to_csv(args.out, index=False)
    print(f"predicted {P} participants, {n} days, {len(nets)} networks, {time.time() - t0:.0f}s on {dev}")


if __name__ == "__main__":
    main()
