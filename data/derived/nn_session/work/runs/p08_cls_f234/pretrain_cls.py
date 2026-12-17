"""Label-free pre-training of the day encoder, variant: participant-identity CLASSIFICATION (cosine softmax over all
participants of the pre-training folds; every day must be told apart from ALL other participants, not only from the
~190 in a batch).  Derived from pretrain_con2.py; the original docstring follows.

Label-free pre-training of the day encoder: participant-contrastive learning.

Two disjoint random sets of days of the same participant are positives, other participants in the batch are
negatives (InfoNCE). Uses no labels, only which days belong to which participant (days.parquet), and only TRAIN
participants in the folds given by --folds (so that held-out folds stay unseen for honest evaluation).

python pretrain_con.py --run NAME --folds 2,3,4 --steps 8000
Writes /work/runs/NAME/enc.pt (encoder weights), ckpt.pt (resume), log.txt.
"""
import argparse, json, os, sys, time, shutil
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from model import DayEncoder, featurise

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--B", type=int, default=256); ap.add_argument("--m", type=int, default=3)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--temp", type=float, default=0.1)
ap.add_argument("--gdrop", type=float, default=0.0, help="per-view probability of blanking a channel group")
ap.add_argument("--no_dayidx", action="store_true")
ap.add_argument("--enc", default="{}"); ap.add_argument("--max_minutes", type=float, default=225)
args = ap.parse_args()
RUN = f"/work/runs/{args.run}"; os.makedirs(RUN, exist_ok=True)
for f in (os.path.abspath(__file__), os.path.dirname(os.path.abspath(__file__)) + "/model.py"): shutil.copy(f, RUN)
json.dump(vars(args), open(f"{RUN}/config.json", "w"), indent=1)
LOG = open(f"{RUN}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

dev = "cuda"; torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
data = load_split("train")
folds = pd.read_csv(f"{CACHE}/folds.csv").set_index("pid").loc[list(data["pid"]), "fold"].to_numpy()
ok = np.isin(folds, [int(f) for f in args.folds.split(",")])
anch = np.where(ok & (data["nd"] >= 2))[0]; single = np.where(ok & (data["nd"] == 1))[0]
log(f"participants: {ok.sum()} in folds {args.folds}; {len(anch)} with >= 2 days (anchors), {len(single)} with 1 day (negatives only)")

enc = DayEncoder(**json.loads(args.enc)).to(dev)
proj = nn.Sequential(nn.Linear(enc.demb, 256), nn.GELU(), nn.Linear(256, 128)).to(dev)
protos = torch.nn.Parameter(torch.randn(int(ok.sum()), 128, device=dev) * 0.1)
params = list(enc.parameters()) + list(proj.parameters()) + [protos]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05, anneal_strategy="cos")
scaler = torch.amp.GradScaler("cuda"); step0 = 0
if os.path.exists(f"{RUN}/ckpt.pt"):
    ck = torch.load(f"{RUN}/ckpt.pt", map_location=dev)
    enc.load_state_dict(ck["enc"]); proj.load_state_dict(ck["proj"]); protos.data.copy_(ck["protos"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    step0 = ck["step"]; rng = np.random.default_rng(args.seed + step0); log("resumed at step", step0)

allp = np.where(ok)[0]; cls_of = np.full(len(ok), -1, np.int64); cls_of[allp] = np.arange(len(allp))
t0 = time.time(); run_loss = 0.0; run_acc = 0.0
for step in range(step0, args.steps):
    people = rng.choice(allp, args.B, replace=False)
    rows, cls = [], []
    for p in people:
        n = int(data["nd"][p]); m = min(args.m, n)
        rows.append(rng.choice(n, m, replace=False) + data["first"][p]); cls.append(np.full(m, cls_of[p]))
    rows = np.concatenate(rows); cls = np.concatenate(cls)
    o = np.argsort(rows); rows, cls = rows[o], cls[o]
    q = torch.from_numpy(data["Q"][rows]).to(dev); fl = torch.from_numpy(data["FL"][rows]).to(dev)
    di = torch.from_numpy(data["dayidx"][rows]).to(dev); tgt = torch.from_numpy(cls).to(dev)
    if args.no_dayidx:
        di = torch.zeros_like(di)
    enc.train()
    with torch.autocast("cuda", dtype=torch.float16):
        x, ctx = featurise(q, fl, di)
        e = enc(x, ctx).float()
    z = F.normalize(proj(e), dim=1)
    logits = z @ F.normalize(protos, dim=1).t() / args.temp
    loss = F.cross_entropy(logits, tgt)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 2.0); scaler.step(opt); scaler.update(); sched.step()
    run_loss += float(loss.detach()); run_acc += float((logits.argmax(1) == tgt).float().mean())
    if (step + 1) % 250 == 0:
        log(f"step {step + 1} loss {run_loss / 250:.4f} top1 {run_acc / 250:.3f} {time.time() - t0:.0f}s"); run_loss = 0.0; run_acc = 0.0
    if (step + 1) % 1000 == 0 or step + 1 == args.steps or (time.time() - t0) / 60 > args.max_minutes:
        torch.save(dict(protos=protos.data, enc=enc.state_dict(), proj=proj.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1), f"{RUN}/ckpt.pt")
        torch.save(enc.state_dict(), f"{RUN}/enc.pt")
        if (time.time() - t0) / 60 > args.max_minutes:
            log("time limit: checkpointed, resume with the same command"); break
log(f"gpu hours {(time.time() - t0) / 3600:.3f}")
