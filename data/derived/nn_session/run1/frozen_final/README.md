# OpenMHC (My Heart Counts) 32-item prediction from raw minute-level data: final model

## What it is
An ensemble of 30 small neural networks (0.9 M parameters each). Every network takes a participant's raw
minute-level days (19 channels x 1,440 minutes per day, all days) and outputs one score for each of the 32 items.

- Input coding (`mhc_io.py`, `model.featurise`): each day is re-coded minute by minute, with no temporal
  downsampling, to a compact uint8 code (square-root companding for steps, distance, flights, energy; 0.8-bpm steps for
  heart rate with 0 = missing; bit-packed sleep/workout flags) plus per-day "channel is NaN" flags. On the GPU this
  becomes 30 float channels per minute (sqrt- and log-scaled values, heart rate + its mask, binary channels, clock-time
  sin/cos) and a per-day context vector (missing-channel flags, empty-channel flags, log day index).
- Day encoder (`model.DayEncoder`): pointwise per-minute MLP across channels, then residual 1-D convolutions at
  1-, 5-, 20- and 60-minute resolution, global pooling -> 256-d day embedding.
- Participant level (`model.PersonNet`): mean and standard deviation of the day embeddings over all the participant's
  days, plus log(number of days) -> MLP -> 32 items (binary: logit; regression: standardised value; banded items:
  softmax over the stored codes, score = expected code).
- Training: (1) label-free pre-training of the day encoder: participant-contrastive learning (two disjoint pairs of
  days of the same participant are positives, other participants in the batch negatives; InfoNCE), 20,000 steps on all
  661,521 training days; (2) short supervised multi-task fine-tuning (8 epochs) on the training participants' labels.
  6 pre-trained encoders (seeds 0-5) x 5 participant folds (each network is fine-tuned on 4/5 of the training
  participants) = 30 networks. Their standardised scores are averaged (constants in `models.json` come from
  out-of-fold scores of training participants).

## Use
    python /work/final/predict.py --data DIR --out FILE.csv
DIR holds minutes.f32, days.parquet, people.parquet. Reads only DIR and this folder; uses the GPU if present.
Measured on the RTX 2060: validation split (121,505 days) 233 s in the acceptance check (the 30 networks share one
featurisation per chunk; about 6 s per network plus about 40 s reading and re-coding). The test split is 2.8 times
larger, so expect about 11 minutes.

## Reproduce
    python /work/final/train.py
About 5.8 GPU-hours on the RTX 2060 (6 x 0.87 h pre-training, 6 x 0.08 h fine-tuning) plus about 5 CPU-minutes for
the cache. Seeds: pre-training 0,1,2,3,4,5; fine-tuning 0,10,20,30,40,50; fold split 20261208. GPU runs are not
bit-for-bit repeatable; expect the validation skill to move by a few tenths of a point between repeats.
The scripts in `src/` are the ones used in the session (`/work/src`); the logs, configurations and out-of-fold scores
of the runs are in `/work/runs/<run>/` (pA_con_all_s0 ... pF_con_all_s5, fA_s0 ... fF_s0), all runs in `/work/runs.csv`.

## How validation was used
Network weights, normalisation constants, the choice of every setting and the ensemble were determined on the
training participants only (5 participant-level folds; for pre-training experiments a stricter protocol in which
the hold-out folds were also excluded from pre-training). The validation split was scored three times, each time for
a complete deliverable through the acceptance check, never to choose between candidates:
v0 (networks trained from scratch, 5 networks) +18.16%, v1 (one pre-trained encoder, 15 networks) +26.31%,
v2 (this model, 30 networks) **+27.26%** (Demographics +58.8, Medical conditions & risk +3.7, Vitals & blood
biomarkers +48.1, Mental well-being +10.4, Sleep & lifestyle +15.4). Cross-validated skill of this model on the
training participants: +25.9%. With 619 validation participants a few points of difference are within chance.

## What the result rests on (ablations on training participants, see /work/NOTEBOOK.md F22)
Protocol: pre-train on training folds 2,3,4, fine-tune, score folds 0,1 (never seen by either stage); 2 seeds.
Full input +23.1; inputs averaged over 5-minute blocks +22.3; over 60-minute blocks +20.2; watch heart rate blanked
+22.4; sleep and workout channels blanked +23.4; iPhone channels blanked +21.0; watch active energy blanked +11.9;
all watch channels blanked +3.3. Without pre-training (from scratch) +15.9.

## Caveat a reader must know
Body weight and BMI are predicted very well (validation Pearson 0.91 and 0.87) because the Apple Watch
"active energy" channel is computed by the device from the body weight the user entered. With that channel blanked,
BMI drops from r = 0.83 to 0.33 and the vitals domain skill from +39 to -6. The model therefore largely reads the
entered weight back out of the calorie stream; this is not physiological inference of body weight from movement.
For the 15% of participants without watch energy data, weight is essentially not predictable (r = 0.16).
The validation skill has a sampling standard deviation of about 2 points (bootstrap, 619 participants).
