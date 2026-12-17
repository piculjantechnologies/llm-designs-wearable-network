#!/usr/bin/env python3
"""Raw minute-level arrays for the neural-network project: every minute, exactly as stored (local only).

Input: OpenMHC processed/daily_hf (Arrow shards; one float32 19 x 1440 matrix per participant-day).
Output in data/derived/nn_raw/<split>/ for train, validation and test:
  minutes.f32      raw float32 memory map, shape (n_days, 19, 1440), C order. The values are the stored float32
                   values, bit for bit: no binning, no rounding, no unit change, no zero-to-missing rule, NaN kept.
  days.parquet     one row per array row: row, pid, day (days since the participant's first included day)
  people.parquet   one row per participant: pid, first_row, n_days (a participant's days are contiguous, in date order)
  labels.parquet   train and validation only: pid and the 32 benchmark tasks (NaN = not in that task's cohort)
plus nn_raw/tasks.json (task types and cohort sizes), nn_raw/manifest.json (counts, SHA-256 of every output file,
source shard list, versions), and nn_raw/build_state/ (row checksums used by the verification pass).
Test labels are never written here. The map from pid to OpenMHC user id and calendar date is written outside this
folder, to data/derived/nn_raw_private/, so that no user id or date sits in a folder that is shown to a model.

Included days = the benchmark's eligible days of each participant (dates of the non-sentinel cells in the
full-history label lookup; identical across a participant's tasks, which is checked here) that exist in the store.
Participant ids are the anonymous ids of the study (tr00000... for training, va... for validation, te... for
test).

Three passes: (1) keys only, to find which included days exist; (2) copy the matrices into the memory maps and record
a CRC-32 per row from the source bytes; (3) re-read every written row from disk, compare its CRC-32 with the source
one, and hash the files. Prints aggregates only.

Usage: .venv/bin/python -I src/build_nn_raw.py BUNDLE_ROOT MINUTE_ROOT [--verify-only]
"""
import glob, hashlib, json, os, platform, sys, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import pyarrow as pa
from openmhc_data import CHANNELS, load_split, load_lookup, task_index, task_types

OUT = os.path.join("data", "derived", "nn_raw")
PRIV = os.path.join("data", "derived", "nn_raw_private")
SPLITS = ["train", "validation", "test"]
C, T = 19, 1440
ROW_BYTES = C * T * 4


def shard_paths(root):
    s = sorted(glob.glob(os.path.join(root, "processed", "daily_hf", "**", "data-*.arrow"), recursive=True))
    if not s:
        raise FileNotFoundError(f"no Arrow shards under {root}/processed/daily_hf")
    return s


def iter_batches(path):
    with pa.memory_map(path) as src:
        try:
            batches = iter(pa.ipc.open_stream(src))
        except pa.ArrowInvalid:
            f = pa.ipc.open_file(src)
            batches = (f.get_batch(i) for i in range(f.num_record_batches))
        for b in batches:
            yield b


def batch_keys(b):
    u = b.column(b.schema.get_field_index("user_id")).to_pylist()
    d = b.column(b.schema.get_field_index("date")).to_pylist()
    return [str(x) for x in u], [str(x)[:10] for x in d]


def batch_values(b):
    a = b.column(b.schema.get_field_index("values"))
    if isinstance(a, pa.ExtensionArray):
        a = a.storage
    leaf = a.flatten().flatten()
    if leaf.type != pa.float32():
        sys.exit(f"stored value type is {leaf.type}, expected float32; stopping so nothing is converted silently")
    if leaf.null_count:
        sys.exit("null values found in the stored matrices; stopping (the store was expected to use NaN)")
    v = leaf.to_numpy(zero_copy_only=True)
    if v.size != b.num_rows * C * T:
        sys.exit("a stored matrix is not 19 x 1440")
    return v.reshape(b.num_rows, C, T)


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            x = f.read(buf)
            if not x:
                break
            h.update(x)
    return h.hexdigest()


def id_maps(bundle, version):
    m = {"train": pd.read_csv(os.path.join("data", "derived", "labeltrained", "train_index.csv"))}
    for s in ("validation", "test"):
        m[s] = pd.read_csv(os.path.join("data", "derived", f"requests_zs_v0.2_{version}", f"{s}_index.csv"))
    return {s: dict(zip(d["user_id"].astype(str), d["custom_id"].astype(str))) for s, d in m.items()}


def verify(counts, OUT):
    """Pass 3: every row on disk against the CRC-32 taken from the source bytes; returns SHA-256 per array file."""
    out = {}
    for s in SPLITS:
        n = counts[s]
        crc = np.load(os.path.join(OUT, "build_state", f"crc_{s}.npy"))
        p = os.path.join(OUT, s, "minutes.f32")
        if os.path.getsize(p) != n * ROW_BYTES or len(crc) != n:
            sys.exit(f"{s}: file size or checksum table does not match {n:,} rows")
        h, bad, t0 = hashlib.sha256(), 0, time.time()
        with open(p, "rb") as f:
            for i in range(n):
                x = f.read(ROW_BYTES)
                h.update(x)
                bad += zlib.crc32(x) != int(crc[i])
        out[s] = h.hexdigest()
        print(f"verify {s}: {n:,} rows re-read, {bad} differ from the source; {time.time() - t0:.0f}s", flush=True)
        if bad:
            sys.exit("verification failed")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle"); ap.add_argument("minute_root")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--out", default=OUT, help="output folder (a test run can point this elsewhere)")
    ap.add_argument("--limit-shards", type=int, default=0, help="test run: read only the first N shards")
    a = ap.parse_args()
    bundle, mroot, verify_only = a.bundle, a.minute_root, a.verify_only
    OUT, PRIV = a.out, a.out.rstrip("/") + "_private"
    margin_gb = 40 if not a.limit_shards else 1
    t0 = time.time()
    version = json.load(open(os.path.join(bundle, "dataset_version.json")))
    lk, tt, split = load_lookup(bundle), task_types(bundle), load_split(bundle)
    idx = {t: task_index(lk, t) for t in tt}
    ids = id_maps(bundle, version["version"])

    # included days per participant, and the check that they are the same for every task that includes the participant
    days, differ = {}, 0
    for s in SPLITS:
        users = [u for u in map(str, split[s]) if any(u in idx[t] for t in idx)]
        if set(users) != set(ids[s]):
            sys.exit(f"{s}: participants with a task ({len(users):,}) differ from the earlier id list ({len(ids[s]):,})")
        for u in users:
            sets = [frozenset(str(d)[:10] for d in idx[t][u][1]) for t in idx if u in idx[t]]
            differ += len(set(sets)) > 1
            days[u] = sorted(frozenset().union(*sets))
    if differ:
        sys.exit(f"{differ} participants have different eligible days across tasks; the layout assumes one day list")
    who = {u: s for s in SPLITS for u in ids[s]}
    wanted = {(u, d) for u, ds in days.items() for d in ds}
    print(f"participants {len(days):,} ({', '.join(f'{s} {len(ids[s]):,}' for s in SPLITS)}); included days in the "
          f"lookup {len(wanted):,}; days identical across tasks for every participant", flush=True)

    shards = shard_paths(mroot)
    if a.limit_shards:
        shards = shards[:a.limit_shards]
    # pass 1: keys only
    present, dup, nrec = set(), 0, 0
    for p in shards:
        for b in iter_batches(p):
            us, ds = batch_keys(b)
            nrec += len(us)
            for k in zip(us, ds):
                if k in wanted:
                    dup += k in present
                    present.add(k)
    absent = len(wanted) - len(present)
    print(f"pass 1: store records {nrec:,}; included days found {len(present):,}; in the lookup but not in the store "
          f"{absent:,}; repeated records {dup:,} (first one kept); {time.time() - t0:.0f}s", flush=True)

    # row layout: per split, participants in pid order, each participant's days in date order
    row_of, counts, tables = {}, {}, {}
    for s in SPLITS:
        r, drows, prows, priv = 0, [], [], []
        for u, pid in sorted(ids[s].items(), key=lambda kv: kv[1]):
            ds = [d for d in days[u] if (u, d) in present]
            d0 = pd.Timestamp(days[u][0])
            if ds:
                prows.append((pid, r, len(ds)))
            for d in ds:
                row_of[(u, d)] = (s, r)
                drows.append((r, pid, (pd.Timestamp(d) - d0).days))
                priv.append((r, pid, u, d))
                r += 1
        counts[s] = r
        tables[s] = (pd.DataFrame(drows, columns=["row", "pid", "day"]).astype({"row": "int64", "day": "int32"}),
                     pd.DataFrame(prows, columns=["pid", "first_row", "n_days"]),
                     pd.DataFrame(priv, columns=["row", "pid", "user_id", "date"]))
    gb = {s: counts[s] * ROW_BYTES / 1e9 for s in SPLITS}
    print("rows: " + ", ".join(f"{s} {counts[s]:,} ({gb[s]:.1f} GB)" for s in SPLITS) + f"; total {sum(gb.values()):.1f} GB",
          flush=True)

    if not verify_only:
        os.makedirs(OUT, exist_ok=True)
        st = os.statvfs(OUT)
        free = st.f_bavail * st.f_frsize / 1e9
        if free < sum(gb.values()) + margin_gb:
            sys.exit(f"only {free:.0f} GB free; need {sum(gb.values()):.0f} GB plus a {margin_gb} GB margin")
        for s in SPLITS:
            os.makedirs(os.path.join(OUT, s), exist_ok=True)
            if os.path.exists(os.path.join(OUT, s, "minutes.f32")):
                sys.exit(f"{OUT}/{s}/minutes.f32 already exists; remove {OUT} first")
        os.makedirs(os.path.join(OUT, "build_state"), exist_ok=True)
        os.makedirs(PRIV, exist_ok=True)
        os.chmod(PRIV, 0o700)
        mm = {s: np.memmap(os.path.join(OUT, s, "minutes.f32"), dtype="<f4", mode="w+", shape=(counts[s], C, T))
              for s in SPLITS if counts[s]}
        crc = {s: np.zeros(counts[s], dtype=np.uint32) for s in SPLITS}
        done = {s: np.zeros(counts[s], dtype=bool) for s in SPLITS}
        nan_cells = np.zeros(C, dtype=np.int64)
        nonzero_cells = np.zeros(C, dtype=np.int64)
        # pass 2: copy
        for i, p in enumerate(shards):
            for b in iter_batches(p):
                us, ds = batch_keys(b)
                hits = [(j, row_of.get(k)) for j, k in enumerate(zip(us, ds))]
                hits = [(j, h) for j, h in hits if h is not None and not done[h[0]][h[1]]]
                if not hits:
                    continue
                v = batch_values(b)
                for j, (s, r) in hits:
                    x = np.ascontiguousarray(v[j])
                    mm[s][r] = x
                    crc[s][r] = zlib.crc32(x.tobytes())
                    done[s][r] = True
                    nan_cells += np.isnan(x).sum(axis=1)
                    nonzero_cells += (np.nan_to_num(x) != 0).sum(axis=1)
            if (i + 1) % 25 == 0:
                n_done = sum(int(done[s].sum()) for s in SPLITS)
                print(f"  pass 2: shards {i + 1}/{len(shards)}, rows written {n_done:,}; {time.time() - t0:.0f}s", flush=True)
        for s in SPLITS:
            if not done[s].all():
                sys.exit(f"{s}: {int((~done[s]).sum())} rows were never written")
            if counts[s]:
                mm[s].flush()
                del mm[s]
            else:
                open(os.path.join(OUT, s, "minutes.f32"), "wb").close()
            np.save(os.path.join(OUT, "build_state", f"crc_{s}.npy"), crc[s])
            d, pp, priv = tables[s]
            d.to_parquet(os.path.join(OUT, s, "days.parquet"), index=False)
            pp.to_parquet(os.path.join(OUT, s, "people.parquet"), index=False)
            priv.to_csv(os.path.join(PRIV, f"rows_{s}.csv"), index=False)
            if s != "test":
                lab = pd.DataFrame({"pid": [pid for _, pid in sorted(ids[s].items(), key=lambda kv: kv[1])]})
                for t in tt:
                    lab[t] = [idx[t][u][0] if u in idx[t] else np.nan
                              for u, _ in sorted(ids[s].items(), key=lambda kv: kv[1])]
                    lab[t] = lab[t].astype("float64")
                lab.to_parquet(os.path.join(OUT, s, "labels.parquet"), index=False)
        tot = sum(counts.values()) * T
        json.dump({"channels": CHANNELS, "nan_share": (nan_cells / tot).round(6).tolist(),
                   "nonzero_share": (nonzero_cells / tot).round(6).tolist()},
                  open(os.path.join(OUT, "build_state", "channel_stats.json"), "w"), indent=1)
        print(f"pass 2 done: all rows written; {time.time() - t0:.0f}s", flush=True)

    array_hash = verify(counts, OUT)

    tasks = {t: {"type": ty, "metric": {"binary": "AUPRC", "ordinal": "Spearman", "continuous": "Pearson"}[ty],
                 **{f"n_{s}": int(sum(u in idx[t] for u in ids[s])) for s in SPLITS}} for t, ty in tt.items()}
    json.dump(tasks, open(os.path.join(OUT, "tasks.json"), "w"), indent=1)
    files = {}
    for s in SPLITS:
        files[f"{s}/minutes.f32"] = {"sha256": array_hash[s], "bytes": counts[s] * ROW_BYTES,
                                     "shape": [counts[s], C, T], "dtype": "<f4"}
        for f in ("days.parquet", "people.parquet", "labels.parquet"):
            p = os.path.join(OUT, s, f)
            if os.path.exists(p):
                files[f"{s}/{f}"] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
    files["tasks.json"] = {"sha256": sha256(os.path.join(OUT, "tasks.json")),
                           "bytes": os.path.getsize(os.path.join(OUT, "tasks.json"))}
    manifest = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "dataset_version": version,
        "source": {"store": "processed/daily_hf", "shards": len(shards),
                   "bytes": int(sum(os.path.getsize(p) for p in shards)),
                   "shard_sizes": {os.path.basename(p): os.path.getsize(p) for p in shards}},
        "records_in_store": nrec, "included_days_in_lookup": len(wanted), "included_days_found": len(present),
        "included_days_absent_from_store": absent, "repeated_records": dup,
        "participants": {s: len(ids[s]) for s in SPLITS},
        "limit_shards": a.limit_shards,
        "participants_with_rows": {s: int(len(tables[s][1])) for s in SPLITS}, "rows": counts,
        "channels": CHANNELS, "files": files,
        "verification": "every row re-read from disk; CRC-32 equal to the CRC-32 of the source bytes",
        "script_sha256": sha256(os.path.abspath(__file__)),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "pyarrow": pa.__version__}}
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(f"done: manifest written; total {sum(gb.values()):.1f} GB; {time.time() - t0:.0f}s")
