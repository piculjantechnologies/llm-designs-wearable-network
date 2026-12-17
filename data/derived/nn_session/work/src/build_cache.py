"""Build the uint8 minute-level cache of a split.  python build_cache.py SPLIT [nproc]"""
import sys, time, os
import numpy as np, pandas as pd
from multiprocessing import Process
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mhc_io import quantise, N_CH, N_MIN, N_Q

split = sys.argv[1]
nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
D = f"/data/{split}"
n = len(pd.read_parquet(f"{D}/days.parquet"))
OUT = f"/work/cache/{split}_q.u8"
CH = 256


def work(k):
    raw = open(f"{D}/minutes.f32", "rb")
    out = np.memmap(OUT, dtype=np.uint8, mode="r+", shape=(n, N_Q, N_MIN))
    lo, hi = n * k // nproc, n * (k + 1) // nproc
    flags = np.zeros((hi - lo, N_CH), bool)
    t = time.time()
    raw.seek(lo * N_CH * N_MIN * 4)
    for a in range(lo, hi, CH):
        b = min(a + CH, hi)
        x = np.frombuffer(raw.read((b - a) * N_CH * N_MIN * 4), dtype="<f4").reshape(b - a, N_CH, N_MIN)
        q, f = quantise(x)
        out[a:b] = q
        flags[a - lo:b - lo] = f
        if k == 0 and ((a - lo) // CH) % 100 == 0:
            print(f"proc0 {a - lo}/{hi - lo} days {time.time() - t:.0f}s", flush=True)
    out.flush()
    np.save(f"/work/cache/{split}_nan_part{k}.npy", flags)


if __name__ == "__main__":
    np.memmap(OUT, dtype=np.uint8, mode="w+", shape=(n, N_Q, N_MIN)).flush()
    t = time.time()
    ps = [Process(target=work, args=(k,)) for k in range(nproc)]
    [p.start() for p in ps]; [p.join() for p in ps]
    fl = np.concatenate([np.load(f"/work/cache/{split}_nan_part{k}.npy") for k in range(nproc)])
    assert len(fl) == n
    np.save(f"/work/cache/{split}_nan.npy", fl)
    for k in range(nproc): os.remove(f"/work/cache/{split}_nan_part{k}.npy")
    print("done", split, n, f"{time.time() - t:.0f}s", "nan-flag share per channel", fl.mean(0).round(3).tolist())
