"""Variant of pretrain_con3.py: participants with a SINGLE day also become anchors. Their two views are the same day
with complementary halves of its twelve 2-hour blocks blanked; days of other participants are block-masked (random
half of the blocks) with probability --pmask so that masked and unmasked views are not separable by population.
Original docstring follows.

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
from model import make_encoder, featurise

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--B", type=int, default=192); ap.add_argument("--m", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--temp", type=float, default=0.1)
ap.add_argument("--gdrop", type=float, default=0.0, help="per-view probability of blanking a channel group")
ap.add_argument("--no_dayidx", action="store_true")
ap.add_argument("--pmask", type=float, default=0.3)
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

enc = make_encoder(json.loads(args.enc)).to(dev)
proj = nn.Sequential(nn.Linear(enc.demb, 256), nn.GELU(), nn.Linear(256, 128)).to(dev)
params = list(enc.parameters()) + list(proj.parameters())
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05, anneal_strategy="cos")
scaler = torch.amp.GradScaler("cuda"); step0 = 0
if os.path.exists(f"{RUN}/ckpt.pt"):
    ck = torch.load(f"{RUN}/ckpt.pt", map_location=dev)
    enc.load_state_dict(ck["enc"]); proj.load_state_dict(ck["proj"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    step0 = ck["step"]; rng = np.random.default_rng(args.seed + step0); log("resumed at step", step0)

allp = np.where(ok)[0]
t0 = time.time(); run_loss = 0.0; run_acc = 0.0; nS = 0
for step in range(step0, args.steps):
    people = rng.choice(allp, args.B, replace=False)
    rows, slot, keep = [], [], []
    for i, p in enumerate(people):
        n = int(data["nd"][p])
        if n == 1:
            r = np.array([data["first"][p], data["first"][p]]); sl_ = np.array([i, args.B + i])
            k = np.zeros(12, bool); k[rng.choice(12, 6, replace=False)] = True
            kp = np.stack([k, ~k])
        else:
            m = min(args.m, n // 2)
            r = rng.choice(n, 2 * m, replace=False) + data["first"][p]; sl_ = np.r_[np.full(m, i), np.full(m, args.B + i)]
            kp = np.ones((2 * m, 12), bool)
            for j in range(2 * m):
                if rng.random() < args.pmask:
                    kp[j] = False; kp[j, rng.choice(12, 6, replace=False)] = True
        rows.append(r); slot.append(sl_); keep.append(kp)
    rows = np.concatenate(rows); slot = np.concatenate(slot); keep = np.concatenate(keep)
    o = np.argsort(rows, kind="stable"); rows, slot, keep = rows[o], slot[o], keep[o]
    q = torch.from_numpy(data["Q"][rows]).to(dev); fl = torch.from_numpy(data["FL"][rows]).to(dev)
    di = torch.from_numpy(data["dayidx"][rows]).to(dev); sl = torch.from_numpy(slot).to(dev)
    km = torch.from_numpy(keep).to(dev).repeat_interleave(120, dim=1)
    q = q * km[:, None, :].to(q.dtype)
    if args.no_dayidx:
        di = torch.zeros_like(di)
    if args.gdrop > 0:
        # blank whole channel groups per view (as if the device/app had not recorded): phone, watch, sleep, workouts
        nsl = 2 * args.B + nS
        dr = torch.rand(nsl, 4, device=dev) < args.gdrop
        dr[:, 1] &= ~dr[:, 0]                       # never blank phone and watch together
        d = dr[sl]
        q = q.clone(); fl = fl.clone()
        q[:, 0:3] = torch.where(d[:, 0, None, None], torch.zeros_like(q[:, 0:3]), q[:, 0:3]); fl[:, 0:3] |= d[:, 0, None]
        q[:, 3:7] = torch.where(d[:, 1, None, None], torch.zeros_like(q[:, 3:7]), q[:, 3:7]); fl[:, 3:7] |= d[:, 1, None]
        q[:, 7] = torch.where(d[:, 2, None], q[:, 7] & 252, q[:, 7]); fl[:, 7:9] |= d[:, 2, None]
        q[:, 7] = torch.where(d[:, 3, None], q[:, 7] & 3, q[:, 7]); q[:, 8] = torch.where(d[:, 3, None], torch.zeros_like(q[:, 8]), q[:, 8]); fl[:, 9:19] |= d[:, 3, None]
    enc.train()
    with torch.autocast("cuda", dtype=torch.float16):
        x, ctx = featurise(q, fl, di)
        e = enc(x, ctx).float()
    nslot = 2 * args.B + nS
    s = torch.zeros(nslot, e.shape[1], device=dev).index_add_(0, sl, e)
    c = torch.zeros(nslot, device=dev).index_add_(0, sl, torch.ones(len(sl), device=dev)).clamp(min=1)
    z = F.normalize(proj(s / c[:, None]), dim=1)
    za = z[:args.B + nS]; zb = z[args.B + nS:]                 # view 1 (B anchors + nS singles), view 2 (B anchors)
    logits = zb @ za.t() / args.temp                             # (B, B+nS): each view-2 must find its view-1
    tgt = torch.arange(args.B, device=dev)
    loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits[:, :args.B].t(), tgt))
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 2.0); scaler.step(opt); scaler.update(); sched.step()
    run_loss += float(loss.detach()); run_acc += float((logits.argmax(1) == tgt).float().mean())
    if (step + 1) % 250 == 0:
        log(f"step {step + 1} loss {run_loss / 250:.4f} top1 {run_acc / 250:.3f} {time.time() - t0:.0f}s"); run_loss = 0.0; run_acc = 0.0
    if (step + 1) % 1000 == 0 or step + 1 == args.steps or (time.time() - t0) / 60 > args.max_minutes:
        torch.save(dict(enc=enc.state_dict(), proj=proj.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1), f"{RUN}/ckpt.pt")
        torch.save(enc.state_dict(), f"{RUN}/enc.pt")
        if (time.time() - t0) / 60 > args.max_minutes:
            log("time limit: checkpointed, resume with the same command"); break
log(f"gpu hours {(time.time() - t0) / 3600:.3f}")
