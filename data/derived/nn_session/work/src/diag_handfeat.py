"""DIAGNOSTIC ONLY (not part of the deliverable): hand-made per-person summaries + gradient-boosted trees, 5-fold CV on
the training participants, to learn what cross-validated skill a strong non-neural baseline reaches on the same folds."""
import numpy as np, pandas as pd, sys, os, json, time, warnings
from multiprocessing import Pool
sys.path.insert(0, "/work/src")
from common import *
warnings.filterwarnings("ignore")
SC = {0: 16., 1: 11., 2: 90., 3: 16., 4: 11., 6: 2.}

def day_feats(q, fl, dayidx):
    n = q.shape[0]; F = {}
    dec = {c: (q[:, c].astype(np.float32) / s) ** 2 for c, s in SC.items()}
    hrm = q[:, 5] > 0; bpm = np.where(hrm, (q[:, 5].astype(np.float32) - 1) / 1.25 + 25, np.nan)
    asleep = (q[:, 7] & 1) > 0; inbed = (q[:, 7] & 2) > 0
    def nanq(a, qs):
        ok = np.isfinite(a).sum(1) >= 5
        out = np.full((len(qs), n), np.nan, np.float32)
        if ok.any(): out[:, ok] = np.nanquantile(a[ok], qs, axis=1)
        return out
    for nm, cs, cd in (("ip", 0, 1), ("w", 3, 4)):
        st, di = dec[cs], dec[cd]; has = st.max(1) > 0
        tot = st.sum(1); F[nm + "_steps"] = np.where(has, tot, np.nan); F[nm + "_actmin"] = np.where(has, (st > 0).sum(1), np.nan)
        walk = st >= 60
        wn = walk.sum(1)
        F[nm + "_walkmin"] = np.where(has, wn, np.nan)
        cad = np.where(walk, st, np.nan); F[nm + "_cad_mean"] = np.where(wn >= 3, np.nanmean(np.where(wn[:, None] >= 3, cad, 0), 1), np.nan)
        F[nm + "_cad_max"] = np.where(has, st.max(1), np.nan)
        stride = np.where(walk & (di > 0), di / np.maximum(st, 1), np.nan)
        F[nm + "_stride"] = np.where(wn >= 3, np.nanmean(np.where(wn[:, None] >= 3, stride, 0), 1), np.nan)
        hs = st.reshape(n, 8, 180).sum(2)
        for h in range(8): F[f"{nm}_steps_h{h}"] = np.where(has, hs[:, h], np.nan)
        act = st > 0; first = np.where(act.any(1), act.argmax(1), np.nan); last = np.where(act.any(1), 1439 - act[:, ::-1].argmax(1), np.nan)
        F[nm + "_first"] = first; F[nm + "_last"] = last
    F["flights"] = np.where(dec[2].max(1) > 0, dec[2].sum(1), np.nan)
    hq = nanq(bpm, [0.05, 0.5, 0.95])
    F["hr_p5"], F["hr_p50"], F["hr_p95"] = hq; F["hr_n"] = hrm.sum(1).astype(np.float32); F["hr_sd"] = np.where(hrm.sum(1) > 5, np.nanstd(np.where(hrm.sum(1)[:, None] > 5, bpm, 0), 1), np.nan)
    wst = dec[3]
    for nm, cond in (("walk", wst >= 60), ("rest", wst == 0), ("night", np.arange(1440)[None, :] < 300 + 0 * wst), ("sleep", asleep)):
        a = np.where(cond & hrm, bpm, np.nan); c = np.isfinite(a).sum(1)
        F["hr_" + nm] = np.where(c >= 3, np.nanmean(np.where(c[:, None] >= 3, a, 0), 1), np.nan)
    en = dec[6]; hasE = en.max(1) > 0
    F["energy"] = np.where(hasE, en.sum(1), np.nan)
    wk = wst >= 60; c = wk.sum(1)
    F["en_per_step"] = np.where(c >= 3, (en * wk).sum(1) / np.maximum((wst * wk).sum(1), 1), np.nan)
    F["en_rest"] = np.where(hasE, np.where(wst == 0, en, 0).sum(1) / np.maximum((wst == 0).sum(1), 1), np.nan)
    for nm, s in (("asleep", asleep), ("inbed", inbed)):
        m = s.sum(1); ok = m >= 180
        F[nm + "_min"] = np.where(ok, m, np.nan)
        # wake time: last sleep minute before 15:00; onset: first sleep minute after 15:00 (else first of the day)
        morning = s[:, :900]; wake = np.where(morning.any(1), 899 - morning[:, ::-1].argmax(1), np.nan)
        eve = s[:, 900:]; onset = np.where(eve.any(1), 900 + eve.argmax(1), np.where(morning.any(1), morning.argmax(1) + 1440, np.nan))
        F[nm + "_wake"] = np.where(ok, wake, np.nan); F[nm + "_onset"] = np.where(ok, onset, np.nan)
        F[nm + "_has"] = ok.astype(np.float32)
    wb = np.stack([(q[:, 7] >> b) & 1 for b in range(2, 8)] + [(q[:, 8] >> b) & 1 for b in range(4)], 1)
    wm = wb.sum(2).astype(np.float32)
    for j in range(10): F[f"wo{j}"] = wm[:, j]
    F["wo_any"] = (wm.sum(1) > 0).astype(np.float32)
    F["has_watch"] = (dec[3].max(1) > 0).astype(np.float32); F["has_hr"] = hrm.any(1).astype(np.float32)
    for j in (2, 7, 9): F[f"nan{j}"] = fl[:, j].astype(np.float32)
    return pd.DataFrame({k: np.asarray(v, np.float32) for k, v in F.items()})

def work(arg):
    split, a, b = arg
    n = len(np.load(f"{CACHE}/{split}_nan.npy"))
    Q = np.memmap(f"{CACHE}/{split}_q.u8", dtype=np.uint8, mode="r", shape=(n, 9, 1440)); FL = np.load(f"{CACHE}/{split}_nan.npy")
    return day_feats(np.asarray(Q[a:b]), FL[a:b], None)

def person_table(split):
    d = load_split(split, in_ram=False); n = len(d["dayidx"])
    with Pool(3) as p:
        df = pd.concat(p.map(work, [(split, a, min(a + 2000, n)) for a in range(0, n, 2000)]), ignore_index=True)
    slot = np.repeat(np.arange(len(d["pid"])), d["nd"])
    g = df.groupby(slot)
    X = pd.concat([g.mean().add_suffix("_m"), g.std().add_suffix("_s"), g.quantile(0.9).add_suffix("_q9")], axis=1)
    X["log_nd"] = np.log(d["nd"]); X["span"] = np.log1p(pd.Series(d["dayidx"]).groupby(slot).max().to_numpy())
    X.index = d["pid"]
    return X

if __name__ == "__main__":
    t = time.time(); X = person_table("train"); X.to_parquet(f"{CACHE}/diag_handfeat_train.parquet"); print("features", X.shape, f"{time.time() - t:.0f}s", flush=True)
    from sklearn.ensemble import HistGradientBoostingRegressor as HR, HistGradientBoostingClassifier as HC
    tasks = make_tasks(); d = load_split("train", in_ram=False); Y = load_labels("train", d["pid"], tasks)
    folds = pd.read_csv(f"{CACHE}/folds.csv").set_index("pid").loc[list(d["pid"]), "fold"].to_numpy()
    Xn = X.to_numpy(np.float32); oof = np.zeros(Y.shape, np.float32)
    for j, tk in enumerate(tasks):
        m = np.isfinite(Y[:, j])
        for f in range(5):
            tr = m & (folds != f); te = folds == f
            kw = dict(max_iter=150, learning_rate=0.04, max_depth=3, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
            if tk["type"] == "binary":
                oof[te, j] = HC(**kw).fit(Xn[tr], Y[tr, j]).predict_proba(Xn[te])[:, 1]
            else:
                oof[te, j] = HR(**kw).fit(Xn[tr], Y[tr, j]).predict(Xn[te])
    res = score_people(oof, d["pid"], pd.read_parquet("/data/train/labels.parquet"), tasks)
    json.dump(res, open("/work/notes/diag_handfeat_cv.json", "w"), indent=1)
    print("DIAG hand features + HGB, 5-fold CV:", short(res))
    print("items: " + " ".join(f"{r['task'][:10]}={r['metric']:.3f}" for r in res["items"]))
