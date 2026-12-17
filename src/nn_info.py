#!/usr/bin/env python3
"""Assemble the read-only information folder shown to the model in the neural-network session (/data/info).

Writes data/derived/nn_session/info/: task_sheet.csv (item descriptions, types, metrics, label codes, cohort sizes and
the reference model's validation metrics; taken from the earlier label-trained pipeline's sheet, which
score_predictions.py also uses), score.py (the validation scorer), DATA_DICTIONARY.md (layout, channels, units,
missing values, days per participant; numbers from the build manifest) and manifest.json (counts and file hashes of the
train and validation arrays only). Also checks that the scorer gives the reference's own numbers the expected way
(a constant-free self-test on random predictions is not informative, so the check is: perfect predictions score
above the reference on every item and the label columns equal the task sheet). Prints aggregates only.

Usage: .venv/bin/python -I src/nn_info.py
"""
import json, os, re, shutil, sys
import numpy as np
import pandas as pd

RAW = os.path.join("data", "derived", "nn_raw")
OUT = os.path.join("data", "derived", "nn_session", "info")
SHEET = os.path.join("data", "derived", "labeltrained", "upload", "task_sheet.csv")
HERE = os.path.dirname(os.path.abspath(__file__))

CH = [("iphone_steps", "steps per minute", "iPhone step count"),
      ("iphone_distance", "metres per minute", "iPhone walking and running distance"),
      ("iphone_flights", "flights per minute", "iPhone flights of stairs climbed"),
      ("watch_steps", "steps per minute", "Apple Watch step count"),
      ("watch_distance", "metres per minute", "Apple Watch walking and running distance"),
      ("watch_hr", "beats per SECOND", "Apple Watch heart rate. The store's own metadata says 'bpm', but the values are "
       "beats per second: multiply by 60 for beats per minute"),
      ("watch_energy", "small calories per minute", "Apple Watch active energy burned; divide by 1000 for kcal"),
      ("sleep_asleep", "0/1", "1 = asleep in that minute (HealthKit sleep analysis)"),
      ("sleep_inbed", "0/1", "1 = in bed in that minute (HealthKit sleep analysis)"),
      ("workout_walking", "0/1", "1 = a recorded walking workout covers that minute"),
      ("workout_cycling", "0/1", "cycling workout"), ("workout_running", "0/1", "running workout"),
      ("workout_other", "0/1", "workout of type 'other'"),
      ("workout_mixed_cardio", "0/1", "mixed metabolic cardio training"),
      ("workout_strength", "0/1", "traditional strength training"), ("workout_elliptical", "0/1", "elliptical"),
      ("workout_hiit", "0/1", "high-intensity interval training"),
      ("workout_functional", "0/1", "functional strength training"), ("workout_yoga", "0/1", "yoga")]


def shape_of(s):
    return re.sub(r"[a-z]", "a", re.sub(r"[A-Z]", "A", re.sub(r"\d", "9", s)))


if __name__ == "__main__":
    man = json.load(open(os.path.join(RAW, "manifest.json")))
    stats = json.load(open(os.path.join(RAW, "build_state", "channel_stats.json")))
    if man.get("limit_shards"):
        sys.exit("the manifest comes from a test build")
    if [c for c, _, _ in CH] != man["channels"]:
        sys.exit("channel names differ from the build's")
    os.makedirs(OUT, exist_ok=True)
    sheet = pd.read_csv(SHEET).drop(columns=["label_column"])
    lines, shapes = [], set()
    for s in ("train", "validation"):
        pe = pd.read_parquet(os.path.join(RAW, s, "people.parquet"))
        lab = pd.read_parquet(os.path.join(RAW, s, "labels.parquet"))
        if set(lab.columns[1:]) != set(sheet["task"]) or len(lab.columns) != len(sheet) + 1:
            sys.exit(f"{s}: label columns differ from the task sheet")
        nd = pe["n_days"].to_numpy()
        shapes |= {shape_of(p) for p in lab["pid"]}
        n_lab = lab.drop(columns="pid").notna().sum()[list(sheet["task"])]     # in the task sheet's order
        col = "n_train_labelled" if s == "train" else "n_validation_labelled"
        if not (n_lab.to_numpy() == sheet[col].to_numpy()).all():
            sys.exit(f"{s}: cohort sizes differ from the task sheet")
        lines.append(f"| {s} | {len(lab):,} | {len(pe):,} | {int(nd.sum()):,} | {man['files'][f'{s}/minutes.f32']['bytes'] / 1e9:.1f} "
                     f"| {int(np.median(nd))} | {int(np.percentile(nd, 10))} | {int(np.percentile(nd, 90))} | {int(nd.max())} "
                     f"| {100 * (nd == 1).mean():.0f}% | {100 * (nd <= 7).mean():.0f}% |")
    test_shapes = {shape_of(p) for p in pd.read_parquet(os.path.join(RAW, "test", "people.parquet"))["pid"]}
    print("participant-id shapes (letters -> a, digits -> 9): train/validation", sorted(shapes), "| test", sorted(test_shapes))
    # scorer check: perfect predictions must beat the reference on every item and give a large positive skill
    sys.path.insert(0, os.path.join(HERE, "nn_sandbox_files"))
    from score import score_table
    lab = pd.read_parquet(os.path.join(RAW, "validation", "labels.parquet"))
    pe = pd.read_parquet(os.path.join(RAW, "validation", "people.parquet"))
    perfect = lab.set_index("pid").fillna(0.0)
    res = score_table(perfect, labels=lab, sheet=sheet, people=pe)
    worst = min(r["metric"] - r["reference"] for r in res["items"])
    n_differs = sum(r["n"] != n for r, n in zip(res["items"], sheet["n_validation_in_linear_reference"]))
    print(f"scorer check with the labels as predictions: skill {res['overall_skill_pct']:+.1f}%, smallest margin over "
          f"the reference {worst:.3f}; items whose scored cohort differs from the reference's cohort: {n_differs}")
    if worst <= 0 or n_differs:
        sys.exit("scorer check failed")

    sheet.to_csv(os.path.join(OUT, "task_sheet.csv"), index=False)
    shutil.copy(os.path.join(HERE, "nn_sandbox_files", "score.py"), os.path.join(OUT, "score.py"))
    keep = {k: v for k, v in man["files"].items() if k.startswith(("train/", "validation/")) or k == "tasks.json"}
    json.dump({"dataset_version": man["dataset_version"], "built": man["built"], "channels": man["channels"],
               "rows": {s: man["rows"][s] for s in ("train", "validation")}, "files": keep,
               "verification": man["verification"]}, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    ch_rows = "\n".join(f"| {i} | {n} | {u} | {d} | {100 * stats['nan_share'][i]:.1f}% | {100 * stats['nonzero_share'][i]:.2f}% |"
                        for i, (n, u, d) in enumerate(CH))
    doc = f"""# Data dictionary

Source: OpenMHC (My Heart Counts), release "{man['dataset_version']['version']}", store `processed/daily_hf`.
Every value in `minutes.f32` is the stored float32 value, copied bit for bit and verified against the source with a
checksum per row. Nothing was resampled, rounded, rescaled, filtered or filled.

## Files

    /data/train/        minutes.f32  days.parquet  people.parquet  labels.parquet
    /data/validation/   minutes.f32  days.parquet  people.parquet  labels.parquet
    /data/info/         task_sheet.csv  score.py  DATA_DICTIONARY.md  manifest.json

- `minutes.f32`: raw little-endian float32, C order, shape (n_days, 19, 1440). One row is one participant-day:
  19 channels by 1,440 minutes; minute 0 is 00:00-00:01 of the participant's local clock.
  `np.memmap(path, dtype="<f4", mode="r", shape=(n_days, 19, 1440))`, with n_days = the number of rows of days.parquet.
- `days.parquet`: `row` (the index into minutes.f32), `pid` (anonymous participant id), `day` (days since that
  participant's first included day; calendar dates are not given; gaps between days are common).
- `people.parquet`: `pid`, `first_row`, `n_days`. A participant's days are contiguous rows first_row ... first_row +
  n_days - 1, in date order. Only participants with at least one day are listed.
- `labels.parquet`: `pid` and one float column per item (32 items); NaN = the participant is not in that item's
  cohort (did not answer). Every participant of the split is listed.
- `task_sheet.csv`: per item: domain, type, metric, description, label codes of banded items, cohort sizes, and the
  validation metric of the benchmark's reference model.
- `manifest.json`: row counts and SHA-256 of the arrays and tables.

The included days are the benchmark's own eligible days for each participant; they are the same for all of a
participant's items.

| split | participants | with sensor days | days | array GB | median days | 10th pct | 90th pct | max | exactly 1 day | 7 days or fewer |
|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(lines)}

## Channels

NaN share and non-zero share are over all minutes of all included days (train, validation and test together).

| index | name | stored unit | meaning | NaN share | non-zero share |
|---|---|---|---|---|---|
{ch_rows}

## Missing values

Both NaN and 0 occur in the store, and a 0 is not always a measured zero. For information only (this rule is NOT
applied to the arrays): the benchmark's own loader turns zeros into missing values as follows. Heart rate 0 is
missing. A step, distance or energy channel that is zero for the whole day is missing for the whole day (device not
worn or carried). In a sleep channel with fewer than 180 minutes set in the day, the zeros are missing. Flights and
workout channels are left as they are. Many participants have no Apple Watch, so channels 3-6 are empty for them.

## Labels

All 32 items are answers the participants gave in questionnaires or profile entries; medical conditions, blood
pressure and cholesterol values are self-reported. The label codes of some banded items are not in natural order
(see `label_codes` in task_sheet.csv); the benchmark scores against the codes as stored. Known issue: the usual
bedtime and wake-up time answers appear to be stored in US Pacific time, not in each participant's local time, so
for participants elsewhere these two labels are shifted by their time-zone offset. The benchmark scores against the
labels as stored, and so does score.py.
"""
    open(os.path.join(OUT, "DATA_DICTIONARY.md"), "w", encoding="utf-8").write(doc)
    print(f"wrote {OUT}: " + ", ".join(sorted(os.listdir(OUT))))
