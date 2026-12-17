"""Supervised multi-task training with participant-level cross-validation.

python train_sup.py --run NAME [--folds 0,1,2,3,4] [--seed 0] [options]
Fold f: train on the training participants whose fold != f, evaluate on those with fold == f (never on /data/validation).
--folds -1 trains on all training participants (no hold-out).
Writes /work/runs/NAME/: config.json, log.txt, model_f{f}.pt, oof.npz (out-of-fold scores), cv.json; appends runs.csv.
"""
import argparse, json, os, sys, time, shutil
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from model import PersonNet

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--B", type=int, default=48); ap.add_argument("--K", type=int, default=12)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--drop", type=float, default=0.3); ap.add_argument("--enc", default="{}"); ap.add_argument("--dh", type=int, default=256)
ap.add_argument("--no_std", action="store_true"); ap.add_argument("--ema", type=float, default=0.995)
ap.add_argument("--eval_cap", type=int, default=48); ap.add_argument("--eval_every", type=int, default=3)
ap.add_argument("--final_cap", type=int, default=0, help="0 = all days in the final hold-out prediction")
ap.add_argument("--init", default="", help="checkpoint with pre-trained encoder weights")
ap.add_argument("--save", type=int, default=1)
ap.add_argument("--con_w", type=float, default=0.0, help="weight of the auxiliary participant-contrastive loss"); ap.add_argument("--con_temp", type=float, default=0.1)
ap.add_argument("--enc_lr_mult", type=float, default=1.0); ap.add_argument("--freeze_enc", action="store_true")
args = ap.parse_args()

RUN = f"/work/runs/{args.run}"; os.makedirs(RUN, exist_ok=True)
shutil.copy(os.path.abspath(__file__), RUN); shutil.copy(os.path.dirname(os.path.abspath(__file__)) + "/model.py", RUN)
shutil.copy(os.path.dirname(os.path.abspath(__file__)) + "/common.py", RUN)
json.dump(vars(args), open(f"{RUN}/config.json", "w"), indent=1)
LOG = open(f"{RUN}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

dev = "cuda"
tasks = make_tasks(); json.dump(tasks, open(f"{RUN}/tasks.json", "w"), indent=1)
n_out = sum(t["n_out"] for t in tasks)
t0 = time.time(); data = load_split("train"); log(f"cache loaded {time.time() - t0:.0f}s, days {len(data['Q'])}")
P = len(data["pid"])
Y = load_labels("train", data["pid"], tasks)
labdf = pd.read_parquet("/data/train/labels.parquet")
folds = pd.read_csv(f"{CACHE}/folds.csv").set_index("pid").loc[list(data["pid"]), "fold"].to_numpy()
Yt = torch.from_numpy(Y.copy()).to(dev)
nd_t = torch.from_numpy(data["nd"]).to(dev)


def make_model():
    return PersonNet(n_out, enc_kw=json.loads(args.enc), dh=args.dh, drop=args.drop, use_std=not args.no_std).to(dev)


def batch_tensors(people, rng):
    rows, slot, half = [], [], []
    for i, p in enumerate(people):
        n = int(data["nd"][p])
        r = rng.choice(n, args.K, replace=False) if n > args.K else rng.permutation(n)
        rows.append(data["first"][p] + r); slot.append(np.full(len(r), i, np.int64)); half.append(np.arange(len(r)) % 2)
    rows = np.concatenate(rows); slot = np.concatenate(slot); half = np.concatenate(half)
    o = np.argsort(rows); rows, slot, half = rows[o], slot[o], half[o]
    return (torch.from_numpy(data["Q"][rows]).to(dev), torch.from_numpy(data["FL"][rows]).to(dev),
            torch.from_numpy(data["dayidx"][rows]).to(dev), torch.from_numpy(slot).to(dev), torch.from_numpy(half).to(dev))


def predict(model, people, cap):
    z = embed_people(model, data, people, cap=cap)
    model.eval()
    with torch.no_grad():
        return outputs_to_scores(model.head(z), tasks).cpu().numpy()


oof = np.full((P, len(tasks)), np.nan, np.float32)
gpu_t0 = time.time()
fold_list = [int(f) for f in args.folds.split(",")]
for f in fold_list:
    torch.manual_seed(args.seed * 100 + f + 1); rng = np.random.default_rng(args.seed * 100 + f + 1)
    tr = np.where(folds != f)[0]; ho = np.where(folds == f)[0]
    model = make_model(); ema = make_model(); ema.load_state_dict(model.state_dict())
    if args.init:
        sd = torch.load(args.init, map_location=dev)
        missing = model.enc.load_state_dict(sd, strict=False); log("init encoder:", missing)
        ema.load_state_dict(model.state_dict())
    if f == fold_list[0]:
        log("params", sum(p.numel() for p in model.parameters()))
    proj = nn.Sequential(nn.Linear(model.enc.demb, 256), nn.GELU(), nn.Linear(256, 128)).to(dev)
    if args.init and args.con_w > 0:
        proj.load_state_dict(torch.load(os.path.dirname(args.init) + "/ckpt.pt", map_location=dev)["proj"])
    groups = []
    if args.con_w > 0:
        groups.append({"params": list(proj.parameters()), "weight_decay": args.wd, "lr": args.lr})
    if args.freeze_enc:
        for p in model.enc.parameters(): p.requires_grad_(False)
    for pref, mult in (("enc.", args.enc_lr_mult), ("head.", 1.0)):
        if pref == "enc." and args.freeze_enc:
            continue
        ps = [(n, p) for n, p in model.named_parameters() if n.startswith(pref)]
        groups.append({"params": [p for n, p in ps if p.ndim > 1], "weight_decay": args.wd, "lr": args.lr * mult})
        groups.append({"params": [p for n, p in ps if p.ndim <= 1], "weight_decay": 0.0, "lr": args.lr * mult})
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps_per = len(tr) // args.B; total = steps_per * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda")
    step = 0
    for ep in range(args.epochs):
        model.train()
        if args.freeze_enc: model.enc.eval()
        perm = rng.permutation(tr); tl = 0.0; te = time.time(); ndays_seen = 0
        for b in range(steps_per):
            people = perm[b * args.B:(b + 1) * args.B]
            q, fl, di, slot, half = batch_tensors(people, rng)
            pt = torch.from_numpy(people).to(dev); n = len(people)
            with torch.autocast("cuda", dtype=torch.float16):
                e = model.embed_days(q, fl, di)
            e = e.float(); d = e.shape[1]; one = torch.ones(len(slot), device=dev)
            s1 = torch.zeros(n, d, device=dev).index_add_(0, slot, e); s2 = torch.zeros(n, d, device=dev).index_add_(0, slot, e * e)
            cnt = torch.zeros(n, device=dev).index_add_(0, slot, one)
            out = model.head(model.pool_from_sums(s1, s2, cnt, nd_t[pt]))
            loss, _ = multitask_loss(out, Yt[pt], tasks)
            if args.con_w > 0:
                hs = slot * 2 + half
                sh = torch.zeros(2 * n, d, device=dev).index_add_(0, hs, e); ch = torch.zeros(2 * n, device=dev).index_add_(0, hs, one)
                ok = (ch.view(n, 2) > 0).all(1)
                za = F.normalize(proj(sh[0::2][ok] / ch[0::2][ok, None]), dim=1); zb = F.normalize(proj(sh[1::2][ok] / ch[1::2][ok, None]), dim=1)
                lg = za @ zb.t() / args.con_temp; tg = torch.arange(len(lg), device=dev)
                loss = loss + args.con_w * 0.5 * (F.cross_entropy(lg, tg) + F.cross_entropy(lg.t(), tg))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            tl += float(loss.detach()); ndays_seen += len(slot)
            d = min(args.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        msg = f"f{f} ep{ep + 1:02d} loss {tl / steps_per:.4f} {time.time() - te:.0f}s {ndays_seen / (time.time() - te):.0f} days/s"
        if len(ho) and ((ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs):
            te = time.time()
            res = score_people(predict(ema, ho, args.eval_cap), data["pid"][ho], labdf, tasks)
            msg += f" | holdout(cap{args.eval_cap}) {short(res)} ({time.time() - te:.0f}s)"
        log(msg)
    if len(ho):
        te = time.time()
        oof[ho] = predict(ema, ho, args.final_cap or None)
        res = score_people(oof[ho], data["pid"][ho], labdf, tasks)
        log(f"f{f} FINAL holdout(all days) {short(res)} ({time.time() - te:.0f}s)")
    if args.save:
        torch.save(ema.state_dict(), f"{RUN}/model_f{f}.pt")
    del model, ema, opt
    torch.cuda.empty_cache()

gpu_h = (time.time() - gpu_t0) / 3600
done = ~np.isnan(oof[:, 0])
row = dict(run=args.run, script="train_sup4.py", seed=args.seed, folds=args.folds, gpu_h=round(gpu_h, 3), cv_skill="", cv_domains="", note="")
if done.any():
    np.savez(f"{RUN}/oof.npz", scores=oof, done=done)
    res = score_people(oof[done], data["pid"][done], labdf, tasks)
    json.dump(res, open(f"{RUN}/cv.json", "w"), indent=1)
    log(f"CV over folds {args.folds} (n={int(done.sum())}): {short(res)}")
    log("items: " + " ".join(f"{r['task'][:10]}={r['metric']:.3f}" for r in res["items"]))
    row.update(cv_skill=res["overall_skill_pct"], cv_domains=json.dumps(res["domain_skill_pct"]))
log(f"gpu hours {gpu_h:.3f}")
rc = "/work/runs.csv"
pd.DataFrame([row]).to_csv(rc, mode="a", header=not os.path.exists(rc), index=False)
