# Data dictionary

Source: OpenMHC (My Heart Counts), release "full", store `processed/daily_hf`.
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
| train | 3,522 | 3,522 | 661,521 | 72.4 | 5 | 1 | 640 | [removed] | 28% | 56% |
| validation | 619 | 619 | 121,505 | 13.3 | 5 | 1 | 616 | [removed] | 29% | 55% |

## Channels

NaN share and non-zero share are over all minutes of all included days (train, validation and test together).

| index | name | stored unit | meaning | NaN share | non-zero share |
|---|---|---|---|---|---|
| 0 | iphone_steps | steps per minute | iPhone step count | 0.2% | 12.14% |
| 1 | iphone_distance | metres per minute | iPhone walking and running distance | 0.2% | 12.47% |
| 2 | iphone_flights | flights per minute | iPhone flights of stairs climbed | 6.1% | 0.70% |
| 3 | watch_steps | steps per minute | Apple Watch step count | 1.6% | 19.40% |
| 4 | watch_distance | metres per minute | Apple Watch walking and running distance | 1.5% | 19.37% |
| 5 | watch_hr | beats per SECOND | Apple Watch heart rate. The store's own metadata says 'bpm', but the values are beats per second: multiply by 60 for beats per minute | 1.6% | 15.01% |
| 6 | watch_energy | small calories per minute | Apple Watch active energy burned; divide by 1000 for kcal | 1.8% | 51.63% |
| 7 | sleep_asleep | 0/1 | 1 = asleep in that minute (HealthKit sleep analysis) | 41.9% | 11.76% |
| 8 | sleep_inbed | 0/1 | 1 = in bed in that minute (HealthKit sleep analysis) | 41.9% | 17.05% |
| 9 | workout_walking | 0/1 | 1 = a recorded walking workout covers that minute | 69.8% | 0.77% |
| 10 | workout_cycling | 0/1 | cycling workout | 73.9% | 0.21% |
| 11 | workout_running | 0/1 | running workout | 74.8% | 0.13% |
| 12 | workout_other | 0/1 | workout of type 'other' | 75.4% | 0.18% |
| 13 | workout_mixed_cardio | 0/1 | mixed metabolic cardio training | 97.0% | 0.00% |
| 14 | workout_strength | 0/1 | traditional strength training | 85.7% | 0.07% |
| 15 | workout_elliptical | 0/1 | elliptical | 81.8% | 0.05% |
| 16 | workout_hiit | 0/1 | high-intensity interval training | 86.4% | 0.04% |
| 17 | workout_functional | 0/1 | functional strength training | 82.6% | 0.03% |
| 18 | workout_yoga | 0/1 | yoga | 83.5% | 0.06% |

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
