#!/usr/bin/env python3
"""Loaders for the local OpenMHC-XS copy, mirroring the public evaluation code (github.com/AshleyLab/OpenMHC,
src/downstream_evaluation/, read 2026-12-06; none of its code is run here).

Rules copied from that code:
  - 32 benchmark tasks = the 41 targets minus the 8 longitudinal ones (7 Watch_* series and `happiness`)
    minus `happiness_categories` (labels/README.md).
  - A task's cohort = users of a split with at least one non-sentinel cell for that task in
    processed/daily_labels_lookup_full_history.parquet (sentinel -1 or -1.0 or NaN); the label is that
    constant cell value; the eligible days are the dates of those cells (provider.py, full-history default).
  - Sensor input: processed/daily_hourly_hf, one row per participant-day, 19 channels x 24 hours.
  - Metrics: AUPRC (binary), Spearman (ordinal), Pearson (regression) (README of downstream_evaluation).
Known deviation: the official code recomputes `age` from birth year at the age-label date through its
Labels API; here the lookup's stored age value is used.

Prints aggregates only when run directly. OpenMHC terms forbid passing on any portion of the data.
Usage: .venv/bin/python -I src/openmhc_data.py BUNDLE_ROOT SENSOR_ROOT
  BUNDLE_ROOT = the verified download (holds data/), SENSOR_ROOT = where archives were extracted (holds processed/)
"""
import glob, json, os, sys, warnings
import numpy as np
import pandas as pd
import pyarrow as pa

CHANNELS = ["iphone_steps", "iphone_distance", "iphone_flights", "watch_steps", "watch_distance", "watch_hr",
            "watch_energy", "sleep_asleep", "sleep_inbed", "workout_walking", "workout_cycling", "workout_running",
            "workout_other", "workout_mixed_cardio", "workout_strength", "workout_elliptical", "workout_hiit",
            "workout_functional", "workout_yoga"]  # constants.py; hourly units per dataset docs (see below)
LONGITUDINAL = {"Watch_BasalEnergyBurned", "Watch_HeartRateVariabilitySDNN", "Watch_RespiratoryRate",
                "Watch_RestingHeartRate", "Watch_StandTime", "Watch_VO2Max", "Watch_WalkingHeartRateAverage",
                "happiness"}
KEY_COLS = {"user_id", "date", "week_start", "n_valid_days", "n_valid_hours"}


def paths(bundle):
    d = os.path.join(bundle, "data")
    splits = sorted(glob.glob(os.path.join(d, "splits", "sharable_users_seed42_2026*.json")))
    if len(splits) != 1:
        raise FileNotFoundError(f"expected one split file in {d}/splits, found {splits}")
    return {"labels": os.path.join(d, "labels"), "processed": os.path.join(d, "processed"), "split": splits[0]}


def load_split(bundle):
    return json.load(open(paths(bundle)["split"]))


def task_types(bundle):
    t = json.load(open(os.path.join(paths(bundle)["labels"], "label_types.json")))
    targets = {k: v["type"] for k, v in t.items() if v.get("target")}
    return {k: v for k, v in targets.items() if k not in LONGITUDINAL and k != "happiness_categories"}


def load_lookup(bundle):
    return pd.read_parquet(os.path.join(paths(bundle)["processed"], "daily_labels_lookup_full_history.parquet"))


def task_index(lookup, task):
    """{user_id: (label, eligible dates)} from non-sentinel cells, as in provider.py."""
    col = lookup[task].to_numpy()
    if np.issubdtype(col.dtype, np.floating):
        valid = ~(np.isnan(col) | (col == -1.0))
    else:
        valid = col != -1
    sub = lookup.loc[valid, ["user_id", "date", task]]
    out = {}
    for uid, g in sub.groupby("user_id", sort=False):
        raw = g[task].iloc[0]
        out[str(uid)] = (float(raw) if np.issubdtype(col.dtype, np.floating) else int(raw), g["date"].to_numpy())
    return out


def iter_hourly(sensor_root):
    """Yield (keys DataFrame, values, mask) per shard of processed/daily_hourly_hf (Hugging Face Arrow stream
    files data-*.arrow); values and mask are float32 arrays of shape (n_days, 19, 24). Stored values are
    zero-filled; mask 1 = missing (official loader.py)."""
    shards = sorted(glob.glob(os.path.join(sensor_root, "processed", "daily_hourly_hf", "data-*.arrow")))
    if not shards:
        raise FileNotFoundError(f"no Arrow shards under {sensor_root}/processed/daily_hourly_hf")
    for p in shards:
        with pa.memory_map(p) as src:
            try:
                tab = pa.ipc.open_stream(src).read_all()
            except pa.ArrowInvalid:
                tab = pa.ipc.open_file(src).read_all()

        def arr2d(name):
            a = tab.column(name).combine_chunks()
            if isinstance(a, pa.ExtensionArray):
                a = a.storage
            flat = a.flatten().flatten().to_numpy(zero_copy_only=False).astype(np.float32)
            return flat.reshape(len(tab), 19, 24)

        keys = pd.DataFrame({"user_id": tab.column("user_id").to_pylist(), "date": tab.column("date").to_pylist(),
                             "n_valid_hours": tab.column("n_valid_hours").to_numpy()})
        yield keys, arr2d("values"), arr2d("mask")
        del tab


def load_hourly(sensor_root):
    """All shards at once (fine for XS; use day_features for the full release)."""
    parts = list(iter_hourly(sensor_root))
    return (pd.concat([k for k, _, _ in parts], ignore_index=True), np.concatenate([v for _, v, _ in parts]),
            np.concatenate([m for _, _, m in parts]))


def day_features(sensor_root, cache_path=None):
    """Per participant-day: NaN-aware mean and SD of each channel over its 24 hours (missing hours = NaN),
    i.e. the per-segment step of the official linear baseline. Returns (keys, F) with F float32 (n_days, 38),
    columns = 19 means then 19 SDs. Cached to cache_path (.npz) if given; the cache holds participant-level
    derived data and must stay local like the release itself."""
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        return pd.DataFrame({"user_id": z["user_id"], "date": z["date"], "n_valid_hours": z["n_valid_hours"]}), z["F"]
    ks, fs = [], []
    for keys, vals, mask in iter_hourly(sensor_root):
        vals[mask > 0.5] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fs.append(np.concatenate([np.nanmean(vals, axis=2), np.nanstd(vals, axis=2)], axis=1).astype(np.float32))
        ks.append(keys)
        del vals, mask
    keys, F = pd.concat(ks, ignore_index=True), np.concatenate(fs)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        # fixed-width unicode arrays, so the cache loads with allow_pickle=False
        np.savez(cache_path, user_id=np.array(keys["user_id"].astype(str).tolist(), dtype="U"),
                 date=np.array(keys["date"].astype(str).tolist(), dtype="U"),
                 n_valid_hours=keys["n_valid_hours"].to_numpy(), F=F)
    return keys, F


if __name__ == "__main__":
    bundle, sensor = sys.argv[1], sys.argv[2]
    split = load_split(bundle)
    tt = task_types(bundle)
    print(f"{len(tt)} benchmark tasks:", dict(pd.Series(tt).value_counts()))
    lk = load_lookup(bundle)
    print("lookup:", lk.shape, "| date dtype:", lk["date"].dtype, "| key cols present:",
          [c for c in lk.columns if c in KEY_COLS])
    missing_tasks = [t for t in tt if t not in lk.columns]
    print("tasks missing from lookup:", missing_tasks)
    print(f"{'task':<36}{'type':<12}{'train':>6}{'val':>5}{'test':>5}  median eligible days (test)")
    for t, ty in tt.items():
        if t in missing_tasks:
            continue
        idx = task_index(lk, t)
        n = {s: sum(u in idx for u in split[s]) for s in split}
        med = np.median([len(idx[u][1]) for u in split["test"] if u in idx]) if n["test"] else float("nan")
        print(f"{t:<36}{ty:<12}{n['train']:>6}{n['validation']:>5}{n['test']:>5}  {med:.0f}")
    keys, vals, mask = load_hourly(sensor)
    print("\nhourly store:", vals.shape, "users:", keys["user_id"].nunique(), "| date format example length:",
          len(str(keys['date'].iloc[0])))
    m1 = mask == 1
    nanv = np.isnan(vals)
    print(f"mask==1 share {m1.mean():.3f}; mask values seen {np.unique(mask)[:5]}; NaN share in values {nanv.mean():.3f}")
    print(f"NaN where mask==1: {nanv[m1].mean():.3f}; NaN where mask==0: {nanv[~m1].mean():.3f}")
    obs = ~nanv
    for c, name in enumerate(CHANNELS[:9]):
        v = vals[:, c, :][obs[:, c, :]]
        print(f"  ch{c:<2} {name:<16} observed share {obs[:, c, :].mean():.3f}  mean {v.mean():.3g}  p99 {np.percentile(v, 99):.3g}")
    w = vals[:, 9:, :]
    print(f"  workout channels: observed share {(~np.isnan(w)).mean():.3f}; share of observed hours ==1: {np.nanmean(w):.4f}")
    lk_keys = set(zip(lk["user_id"].astype(str), lk["date"].astype(str)))
    hk = set(zip(keys["user_id"].astype(str), keys["date"].astype(str)))
    print(f"lookup rows {len(lk_keys)}, hourly rows {len(hk)}, overlap {len(lk_keys & hk)}")
