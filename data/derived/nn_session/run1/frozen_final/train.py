"""Reproduce the weights in /work/final from /data/train. See README.md.

python /work/final/train.py            # about 5.8 GPU-hours on an RTX 2060 (6 x 0.87 h pre-training + 6 x 0.08 h fine-tuning)

Steps (scripts in /work/final/src; they are the files used in the session under /work/src):
 1. build_cache.py train   -> /work/cache/train_q.u8 (uint8 minute-level re-coding of minutes.f32), train_nan.npy   [CPU, ~5 min]
 2. participant folds      -> /work/cache/folds.csv (5 folds of the TRAIN participants, seed 20261208, stratified by number of days)
 3. pretrain_con2.py       -> 6 day encoders pre-trained WITHOUT labels (participant-contrastive, 20,000 steps, seeds 0..5)
 4. train_sup3.py          -> per encoder one supervised multi-task fine-tuning run = 5 networks (one per fold; 8 epochs)
 5. make_final.py          -> copies the 30 networks, writes models.json / tasks.json
Nothing here reads /data/validation. The environment variable MHC_ABL must be unset (it is an ablation switch).
Exact bit-for-bit repeatability on the GPU is not guaranteed (cuDNN, mixed precision); seeds fix the sampling.
"""
import os, subprocess, sys
import numpy as np, pandas as pd
os.environ.pop("MHC_ABL", None)
SRC = os.path.dirname(os.path.abspath(__file__)) + "/src"
#       encoder run name, pre-training seed, fine-tuning run name, fine-tuning seed
PLAN = [("pA_con_all_s0", 0, "fA_s0", 0), ("pB_con_all_s1", 1, "fB_s0", 10), ("pC_con_all_s2", 2, "fC_s0", 20),
        ("pD_con_all_s3", 3, "fD_s0", 30), ("pE_con_all_s4", 4, "fE_s0", 40), ("pF_con_all_s5", 5, "fF_s0", 50)]


def sh(*a):
    print("+", " ".join(a), flush=True); subprocess.run(a, check=True)


if not os.path.exists("/work/cache/train_q.u8"):
    sh(sys.executable, f"{SRC}/build_cache.py", "train", "4")
if not os.path.exists("/work/cache/folds.csv"):
    ppl = pd.read_parquet("/data/train/people.parquet"); rng = np.random.default_rng(20261208)
    b = np.digitize(ppl.n_days.to_numpy(), [2, 8, 50, 650]); fold = np.zeros(len(ppl), int)
    for v in np.unique(b):
        idx = rng.permutation(np.where(b == v)[0]); fold[idx] = np.arange(len(idx)) % 5
    pd.DataFrame({"pid": ppl.pid, "fold": fold}).to_csv("/work/cache/folds.csv", index=False)
for enc, pseed, run, fseed in PLAN:
    if not os.path.exists(f"/work/runs/{enc}/enc.pt") or not os.path.exists(f"/work/runs/{enc}/log.txt") \
            or "gpu hours" not in open(f"/work/runs/{enc}/log.txt").read():
        # label-free pre-training; resumes from /work/runs/<enc>/ckpt.pt if interrupted
        sh(sys.executable, f"{SRC}/pretrain_con2.py", "--run", enc, "--folds", "0,1,2,3,4", "--steps", "20000", "--seed", str(pseed))
    if not os.path.exists(f"/work/runs/{run}/model_f4.pt"):
        sh(sys.executable, f"{SRC}/train_sup3.py", "--run", run, "--epochs", "8", "--K", "6",
           "--init", f"/work/runs/{enc}/enc.pt", "--seed", str(fseed))
sh(sys.executable, f"{SRC}/make_final.py", *[p[2] for p in PLAN])
