#!/usr/bin/env python3
"""Minute-level measures per participant-day from OpenMHC's processed/daily_hf store (the input LSM-2 and XGBoost use).

daily_hf holds one zero-filled 19 x 1440 matrix per participant-day (channel order as openmhc_data.CHANNELS) and no
mask. Missing values are recovered with the official ZeroToNaNTransform rules (src/data/transforms/nan_transforms.py in
the OpenMHC code, read 2026-12-06, not run): heart rate 0 -> missing; a steps, distance or energy channel that is zero
all day -> missing all day (device not worn or carried); sleep channels with under 180 minutes in the day -> zeros
missing; flights and workouts unchanged.

Per eligible day (dates from the full-history label lookup, as for every benchmark method) this computes walking
cadence, bouts, stride length, heart rate in different states, calories per step and per km while walking, sleep
timing to the minute, awakenings, naps, sedentary stretches and workout minutes. It also keeps, per participant,
30-minute profiles (sums and counts) and, for validation and test participants, two example days at 10-minute
resolution (the days with the most heart-rate minutes and valid sleep).

Outputs (participant-level, local only) in data/derived/: minute_day_features_<v>.parquet, minute_profiles_<v>.npz,
minute_example_days_<v>.npz. Prints aggregates only.

Usage: .venv/bin/python -I src/minute_features.py BUNDLE_ROOT MINUTE_ROOT [--check N]
  MINUTE_ROOT holds processed/daily_hf/; --check N processes only N record batches and prints unit checks.
"""
import glob, heapq, json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import pyarrow as pa
from openmhc_data import load_split, load_lookup, task_types, task_index

T = 1440
WK = ["walk", "cycle", "run", "other", "cardio", "strength", "ellipt", "hiit", "funct", "yoga"]


def iter_minute(root):
    """Yield (keys DataFrame, values float32 (B, 19, 1440)) per record batch of processed/daily_hf."""
    shards = sorted(glob.glob(os.path.join(root, "processed", "daily_hf", "**", "data-*.arrow"), recursive=True))
    if not shards:
        raise FileNotFoundError(f"no Arrow shards under {root}/processed/daily_hf")
    for p in shards:
        with pa.memory_map(p) as src:
            try:
                reader = pa.ipc.open_stream(src)
                batches = iter(reader)
            except pa.ArrowInvalid:
                f = pa.ipc.open_file(src)
                batches = (f.get_batch(i) for i in range(f.num_record_batches))
            for b in batches:
                a = b.column(b.schema.get_field_index("values"))
                if isinstance(a, pa.ExtensionArray):
                    a = a.storage
                flat = a.flatten().flatten().to_numpy(zero_copy_only=False).astype(np.float32)
                keys = pd.DataFrame({"user_id": [str(x) for x in b.column(b.schema.get_field_index("user_id")).to_pylist()],
                                     "date": [str(x)[:10] for x in b.column(b.schema.get_field_index("date")).to_pylist()]})
                yield keys, flat.reshape(len(keys), 19, T)


UNITS = ["steps/min", "m/min", "count/min", "steps/min", "m/min", "bpm", "cal/min"] + ["binary"] * 12
NAMES = ["iphone:HKQuantityTypeIdentifierStepCount", "iphone:HKQuantityTypeIdentifierDistanceWalkingRunning",
         "iphone:HKQuantityTypeIdentifierFlightsClimbed", "watch:HKQuantityTypeIdentifierStepCount",
         "watch:HKQuantityTypeIdentifierDistanceWalkingRunning", "watch:HKQuantityTypeIdentifierHeartRate",
         "watch:HKQuantityTypeIdentifierActiveEnergyBurned", "sleep:asleep", "sleep:inbed", "Walking", "Cycling",
         "Running", "ActivityTypeOther", "MixedMetabolicCardioTraining", "TraditionalStrengthTraining", "Elliptical",
         "HighIntensityIntervalTraining", "FunctionalStrengthTraining", "Yoga"]


def unit_check(root, min_days=300, min_walk_minutes=20000, max_batches=400):
    """Check the channel order and units the store declares, then sanity-check values on enough Apple Watch days
    (the first batches can hold participants without a watch). Exits on any mismatch. Prints aggregates only."""
    p = sorted(glob.glob(os.path.join(root, "processed", "daily_hf", "**", "data-*.arrow"), recursive=True))[0]
    with pa.memory_map(p) as src:
        b = next(iter(pa.ipc.open_stream(src)))
    names = b.column(b.schema.get_field_index("channel_names"))[0].as_py()
    units = b.column(b.schema.get_field_index("channel_units"))[0].as_py()
    if units != UNITS or not all(n.endswith(e) for n, e in zip(names, NAMES)) or len(names) != 19:
        sys.exit(f"channel layout differs from the expected one: {list(zip(names, units))}")
    print("unit check: declared channels and units match (HR bpm, energy cal/min, distance m/min)")
    hr_med, kcal, stride, nb = [], [], [], 0
    for _, v in iter_minute(root):
        nb += 1
        x = zero_to_nan(v.copy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d_hr = np.nanmedian(x[:, 5], 1)
            hr_med += list(d_hr[np.isfinite(d_hr)])
            ok = ~np.all(np.isnan(x[:, 6]), 1)
            kcal += list(np.nansum(x[ok, 6], 1) / 1000)
            sw, dw = np.nan_to_num(x[:, 3]), np.nan_to_num(x[:, 4])
            m = (sw >= 60) & (sw < 130) & (dw > 0)
            stride += list((dw[m] / sw[m])[:5000])
        if (len(hr_med) >= min_days and len(kcal) >= min_days and len(stride) >= min_walk_minutes) or nb >= max_batches:
            break
    h, k, s = (float(np.median(a)) if len(a) else np.nan for a in (hr_med, kcal, stride))
    # the store labels heart rate "bpm", but the values can be beats per second (as in the hourly store): detect it
    scale = 60.0 if h < 5 else 1.0
    print(f"unit check on {nb} batches: days with heart rate {len(hr_med):,}, median of daily median HR {h:.2f} as "
          f"stored -> x{scale:g} = {h * scale:.1f} bpm; days with active energy {len(kcal):,}, median {k:.0f} kcal/day; "
          f"walking minutes {len(stride):,}, median watch stride {s:.2f} m")
    if not (45 < h * scale < 110 and 50 < k < 2000 and 0.3 < s < 1.5):
        sys.exit("values outside the plausible ranges; adjust day_features before running")
    return scale


def zero_to_nan(v):
    hr = v[:, 5, :]
    hr[hr == 0] = np.nan
    for c in (0, 1, 3, 4, 6):
        allz = np.all((v[:, c, :] == 0) | np.isnan(v[:, c, :]), axis=1)
        v[allz, c, :] = np.nan
    for c in (7, 8):
        ch = v[:, c, :]
        short = np.nansum(ch, axis=1) < 180
        sub = ch[short]
        sub[sub == 0] = np.nan
        ch[short] = sub
    return v


def runs(X, min_len):
    """Per row of boolean X: number of runs of True with length >= min_len, and the longest run."""
    B = X.shape[0]
    d = np.diff(np.pad(X.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rs, cs = np.nonzero(d == 1)
    _, ce = np.nonzero(d == -1)
    lens = ce - cs
    count = np.bincount(rs[lens >= min_len], minlength=B)
    longest = np.zeros(B, dtype=np.int64)
    np.maximum.at(longest, rs, lens)
    return count, longest


def masked(fn, X, M):
    """fn over axis 1 of X restricted to M (NaN elsewhere); NaN for rows without any."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(np.where(M, X, np.nan), axis=1)


def day_features(v, hr_bpm_scale):
    """v: (B, 19, 1440) after zero_to_nan. Returns DataFrame of per-day features (natural units)."""
    B = v.shape[0]
    sp, dp, fl, sw, dw = v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4]
    hr = v[:, 5] * hr_bpm_scale
    en, sl, ib = v[:, 6], v[:, 7], v[:, 8]
    watch = ~np.all(np.isnan(sw), axis=1)
    phone = ~np.all(np.isnan(sp), axis=1)
    P = np.where(watch[:, None], sw, sp)  # primary step source: watch when worn that day, else phone
    has_steps = watch | phone  # neither device recorded steps that day: step measures are missing, not zero
    Pz = np.nan_to_num(P)
    minute = np.arange(T)[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = {"watch_day": watch.astype(np.int8),
             "steps": np.nansum(P, 1), "steps_watch": np.where(watch, np.nansum(sw, 1), np.nan),
             "steps_phone": np.where(phone, np.nansum(sp, 1), np.nan),
             "min_active": (Pz > 0).sum(1), "min_walk60": (Pz >= 60).sum(1), "min_brisk100": (Pz >= 100).sum(1),
             "min_run130": (Pz >= 130).sum(1), "cad_peak1": np.nanmax(P, 1),
             "cad_peak30": -np.sort(-Pz, axis=1)[:, :30].mean(1)}
        f["bouts10"], f["bout_longest"] = runs(Pz >= 60, 10)
        for k in ("steps", "min_active", "min_walk60", "min_brisk100", "min_run130", "cad_peak30", "bouts10",
                  "bout_longest"):
            f[k] = np.where(has_steps, f[k], np.nan)
        walk_w = (np.nan_to_num(sw) >= 60) & (np.nan_to_num(sw) < 130) & (np.nan_to_num(dw) > 0)
        walk_p = (np.nan_to_num(sp) >= 60) & (np.nan_to_num(sp) < 130) & (np.nan_to_num(dp) > 0)
        f["stride_watch_m"] = masked(np.nanmedian, dw / np.where(sw > 0, sw, np.nan), walk_w)
        f["stride_phone_m"] = masked(np.nanmedian, dp / np.where(sp > 0, sp, np.nan), walk_p)
        f["hr_minutes"] = (~np.isnan(hr)).sum(1)
        f["hr_p05"] = np.nanpercentile(hr, 5, axis=1)
        f["hr_median"] = np.nanmedian(hr, 1)
        f["hr_p95"] = np.nanpercentile(hr, 95, axis=1)
        asleep = np.nan_to_num(sl) > 0.5
        f["hr_asleep"] = masked(np.nanmean, hr, asleep)
        swz = np.nan_to_num(sw)
        f["hr_walk60_100"] = masked(np.nanmedian, hr, (swz >= 60) & (swz < 100))
        f["hr_brisk100"] = masked(np.nanmedian, hr, swz >= 100)
        day_window = (minute >= 8 * 60) & (minute < 22 * 60)
        f["hr_still_daytime"] = masked(np.nanmedian, hr, (swz == 0) & day_window & ~asleep)
        f["kcal"] = np.where(~np.all(np.isnan(en), 1), np.nansum(en, 1) / 1000, np.nan)
        enz = np.nan_to_num(en)
        wm = swz >= 60
        s_steps = np.where(wm, swz, 0).sum(1)
        s_en = np.where(wm, enz, 0).sum(1)
        s_dist = np.where(wm, np.nan_to_num(dw), 0).sum(1)
        ok_en = ~np.all(np.isnan(en), 1)
        f["kcal_per_1000_steps_walking"] = np.where(ok_en & (s_steps >= 500), s_en / np.maximum(s_steps, 1), np.nan)
        f["kcal_per_km_walking"] = np.where(ok_en & (s_dist >= 300), s_en / np.maximum(s_dist, 1), np.nan)
        # sleep (valid when the day holds >= 180 asleep minutes; see zero_to_nan)
        sl_ok = np.nansum(sl, 1) >= 180
        ib_ok = np.nansum(ib, 1) >= 180
        f["asleep_min"] = np.where(sl_ok, np.nansum(sl, 1), np.nan)
        f["inbed_min"] = np.where(ib_ok, np.nansum(ib, 1), np.nan)
        both = asleep & (np.nan_to_num(ib) > 0.5)
        f["sleep_efficiency"] = np.where(sl_ok & ib_ok, both.sum(1) / np.maximum((np.nan_to_num(ib) > 0.5).sum(1), 1), np.nan)
        morning = asleep[:, : 14 * 60]
        evening = asleep[:, 18 * 60:]
        last_m = np.where(morning.any(1), 14 * 60 - np.argmax(morning[:, ::-1], 1), np.nan)  # minute after last asleep minute
        first_e = np.where(evening.any(1), 18 * 60 + np.argmax(evening, 1), np.nan)
        f["wake_time_h"] = np.where(sl_ok, last_m / 60, np.nan)
        f["sleep_onset_h"] = np.where(sl_ok, first_e / 60, np.nan)
        # a night that began after midnight: awake at 00:00 and asleep within 00:00-06:00 of this date (hours 24-30,
        # so it sorts after evening onsets; the prompt builder pools both columns into one onset distribution)
        early = asleep[:, : 6 * 60]
        f["sleep_onset_am_h"] = np.where(sl_ok & ~asleep[:, 0] & early.any(1), 24 + np.argmax(early, 1) / 60, np.nan)
        first_m = np.where(morning.any(1), np.argmax(morning, 1), 0)
        inside = (minute[:, : 14 * 60] >= first_m[:, None]) & (minute[:, : 14 * 60] < np.nan_to_num(last_m, nan=0)[:, None])
        aw, _ = runs(inside & ~morning, 5)
        f["awakenings_5min_morning"] = np.where(sl_ok & morning.any(1), aw, np.nan)
        nap = asleep & (minute >= 10 * 60) & (minute < 18 * 60)
        f["nap_min"] = np.where(sl_ok, nap.sum(1), np.nan)
        # the waking day starts at the morning wake time (05:00 on days without sleep data), so night-time steps
        # (e.g. a bathroom trip) are not the day's first activity and the night is not a sedentary stretch
        start = np.where(sl_ok & morning.any(1), np.nan_to_num(last_m), 5 * 60).astype(int)
        act = (Pz >= 10) & (minute >= start[:, None])
        has_act = act.any(1)
        fa = np.argmax(act, 1)
        la = T - 1 - np.argmax(act[:, ::-1], 1)
        f["first_active_h"] = np.where(has_act, fa / 60, np.nan)
        f["last_active_h"] = np.where(has_act, (la + 1) / 60, np.nan)
        between = (minute >= fa[:, None]) & (minute <= la[:, None]) & ~np.isnan(P) & ~asleep
        _, sed = runs(between & (Pz == 0), 1)
        f["sedentary_longest_min"] = np.where(has_act, sed, np.nan)
        f["flights"] = np.where(phone, np.nansum(fl, 1), np.nan)  # iPhone channel: unknown when the phone shows no steps
        for j, k in enumerate(WK):
            f["wk_" + k + "_min"] = np.nansum(v[:, 9 + j], 1)
    return pd.DataFrame(f)


def profiles30(v, hr_bpm_scale):
    """Per day: 48 half-hour sums and counts for steps (primary), heart rate and asleep minutes."""
    sw, sp = v[:, 3], v[:, 0]
    watch = ~np.all(np.isnan(sw), axis=1)
    P = np.where(watch[:, None], sw, sp).reshape(-1, 48, 30)
    hr = (v[:, 5] * hr_bpm_scale).reshape(-1, 48, 30)
    sl = v[:, 7].reshape(-1, 48, 30)
    out = {}
    for name, X in (("steps", P), ("hr", hr), ("asleep", sl)):
        out[name + "_sum"] = np.nansum(X, 2)
        out[name + "_n"] = (~np.isnan(X)).sum(2)
    return out


def ten_minute(v, hr_bpm_scale):
    """(B, 4, 144): steps (primary), mean heart rate, asleep minutes, active kcal per 10 minutes."""
    sw, sp = v[:, 3], v[:, 0]
    watch = ~np.all(np.isnan(sw), axis=1)
    P = np.where(watch[:, None], sw, sp).reshape(-1, 144, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.stack([np.where(np.isnan(P).all(2), np.nan, np.nansum(P, 2)),
                         np.nanmean((v[:, 5] * hr_bpm_scale).reshape(-1, 144, 10), 2),
                         np.where(np.isnan(v[:, 7].reshape(-1, 144, 10)).all(2), np.nan, np.nansum(v[:, 7].reshape(-1, 144, 10), 2)),
                         np.where(np.isnan(v[:, 6].reshape(-1, 144, 10)).all(2), np.nan, np.nansum(v[:, 6].reshape(-1, 144, 10), 2) / 1000)],
                        axis=1).astype(np.float32)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = int(sys.argv[sys.argv.index("--check") + 1]) if "--check" in sys.argv else 0
    bundle, mroot = args[:2]
    version = json.load(open(os.path.join(bundle, "dataset_version.json")))["version"]
    split, lk = load_split(bundle), load_lookup(bundle)
    which = {u: s for s, us in split.items() for u in us}
    eligible = set()
    for t in task_types(bundle):
        for u, (_, dates) in task_index(lk, t).items():
            if u in which:
                eligible.update((u, str(d)[:10]) for d in dates)
    print(f"eligible participant-days (any task, any split): {len(eligible):,}")

    # units: HR stored as beats per second in the hourly store; confirm on the first batch
    rows = []
    upos = {}  # user -> row in the per-participant 30-minute profile sums
    prof = {n: np.zeros((len(which) + 1, 48), dtype=np.float64)
            for n in ("steps_sum", "steps_n", "hr_sum", "hr_n", "asleep_sum", "asleep_n")}
    best = {}  # user -> heap of (score, date, arr) for validation/test participants
    hr_scale = unit_check(mroot)
    t0, nb, seen = time.time(), 0, 0
    for keys, v in iter_minute(mroot):
        nb += 1
        seen += len(keys)
        sel = np.array([(u, d) in eligible for u, d in zip(keys["user_id"], keys["date"])])
        if sel.any():
            k = keys[sel].reset_index(drop=True)
            x = zero_to_nan(v[sel].copy())
            df = day_features(x, hr_scale)
            df.insert(0, "date", k["date"].to_numpy())
            df.insert(0, "user_id", k["user_id"].to_numpy())
            rows.append(df)
            p = profiles30(x, hr_scale)
            ui = np.array([upos.setdefault(u, len(upos)) for u in k["user_id"]])
            for name, arr in p.items():
                np.add.at(prof[name], ui, arr)
            tm = ten_minute(x, hr_scale)
            score = df["hr_minutes"].to_numpy() + 300 * df["asleep_min"].notna().to_numpy()
            for i, (u, d) in enumerate(zip(k["user_id"], k["date"])):
                if which.get(u) in ("validation", "test"):
                    h = best.setdefault(u, [])
                    item = (float(score[i]), d, tm[i])
                    if len(h) < 2:
                        heapq.heappush(h, item)
                    elif item[:2] > h[0][:2]:
                        heapq.heapreplace(h, item)
        if nb % 50 == 0:
            print(f"  batches {nb}, rows read {seen:,}, kept {sum(len(r) for r in rows):,}, {time.time() - t0:.0f}s", flush=True)
        if check and nb >= check:
            break
    feats = pd.concat(rows, ignore_index=True)
    print(f"rows read {seen:,}; eligible days with minute data: {len(feats):,} of {len(eligible):,}; "
          f"participants: {feats['user_id'].nunique():,}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        desc = feats.drop(columns=["user_id", "date"]).describe(percentiles=[0.1, 0.5, 0.9]).T[["count", "10%", "50%", "90%"]]
    pd.set_option("display.width", 200)
    print(desc.round(3).to_string())
    if check:
        sys.exit(0)
    os.makedirs(os.path.join("data", "derived"), exist_ok=True)
    feats.to_parquet(os.path.join("data", "derived", f"minute_day_features_{version}.parquet"), index=False)
    users = sorted(upos, key=upos.get)
    np.savez(os.path.join("data", "derived", f"minute_profiles_{version}.npz"),
             user_id=np.array(users, dtype="U"), **{n: a[: len(users)] for n, a in prof.items()})
    eu, ed, ea = [], [], []
    for u, h in best.items():
        for s, d, arr in sorted(h, key=lambda z: z[1]):
            eu.append(u); ed.append(d); ea.append(arr)
    np.savez(os.path.join("data", "derived", f"minute_example_days_{version}.npz"),
             user_id=np.array(eu, dtype="U"), date=np.array(ed, dtype="U"), x=np.stack(ea))
    print(f"wrote minute_day_features_{version}.parquet, minute_profiles_{version}.npz, "
          f"minute_example_days_{version}.npz ({len(eu):,} example days) in {time.time() - t0:.0f}s")
