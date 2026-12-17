# Lab notebook: neural network on raw minute-level My Heart Counts data (OpenMHC, 32 items)

Session start 2026-12-08 00:13. Budgets: GPU 48 h, API US$97. All times local.

## 1. Current state (update this first)
- FINAL. /work/final holds deliverable **v2** (predict.py, train.py, README.md, src/, models.json, tasks.json,
  30 weight files): 30 networks = 6 label-free pre-trained encoders (pA..pF, seeds 0..5, participant-contrastive,
  20k steps on all train participants) x one 5-fold fine-tuning run each (fA_s0 ... fF_s0; 8 epochs).
  Acceptance check 12-08 22:15: **validation skill +27.26%** (Demo +58.8, Medical +3.7, Vitals +48.1, Mental +10.4,
  Sleep & lifestyle +15.4); predict.py 233 s on validation, about 11 min expected on test.
  5-fold CV skill of the same ensemble on train participants: +25.94 (bootstrap sd 0.73; F23).
- After that check only two cosmetic edits were made in /work/final: predict.py removes the MHC_ABL ablation
  variable from the environment before importing the model; src/make_final.py copies model.py/mhc_io.py from its own
  folder. `python final/train.py` was run as a smoke test (all runs present -> it only re-assembled; identical
  models.json md5).
- predict.py verified against the development code path on validation without labels (src/check_predict.py):
  max abs difference 0.008 on summed scores with sd ~26.8, per-item correlation 1.000000.
- Train/validation participant overlap checked: 0. Validation was scored 3 times, each for a complete deliverable
  (section 6), never to choose between candidates.
- GPU used: about 24 of 48 h. Stopped because every further lever tested (pre-training and fine-tuning settings,
  architectures, more encoders, read-outs) landed within noise of the current model (F10, F13, F18-F21, F25).
- Development metrics: (a) clean protocol "f234->01" (pre-train on folds 2,3,4, fine-tune, score folds 0,1; noise of
  one run about +-0.7, so 2 seeds are averaged), (b) 5-fold CV with encoder pre-trained on all train people
  (slightly optimistic, see D8).

## 2. Facts about the data (from /data/info and own checks, aggregates only)
- train 3,522 people / 661,521 days; validation 619 / 121,505. n_days per person: median 5, 25% have 1, 10% > 640.
- In a 3,000-day sample a channel is either NaN for the whole day or has no NaN at all (never partial).
- Continuous channels hold fractional values (HealthKit spreads samples over minutes): [observed ranges of steps, distance, heart rate and energy removed from this copy]. HR is sparse
  (median 174 minutes with HR per watch day).
- Random reads from the raw float32 file on the USB SSD are slow (~20 days/s cold); sequential ~400 MB/s.
- Labels: every train person has >= 1 label, median 19 of 32. Sex 79% male, work 80% yes; rare conditions have
  13-91 positives in train. Bed/wake labels are time-zone shifted (GoSleepTime code 4 "daytime" is the most common).
- log(n_days) correlates with age (Spearman 0.27), work (-0.17), sleep diagnosis (0.13): record length is informative.

## 3. Design decisions (with reasons)
D1. **Input cache = lossy-light uint8 re-coding at full minute resolution** (src/mhc_io.py): 7 continuous channels
    square-root companded to uint8 (HR: 0.8-bpm steps, 0 = missing), 12 binary channels bit-packed in 2 bytes, plus a
    per-day NaN flag per channel. 9 bytes/minute -> train 8.6 GB, fits in RAM, so days can be sampled at random
    (the raw 72 GB cannot). Measured mean relative coding error 1-3% (steps 1.2%, distance 2.6%, energy 1.7%, HR 0.2 bpm).
    No temporal downsampling: walking cadence and stride need minute resolution. predict.py applies the same coding.
D2. **Network sees per minute** (src/model.py featurise): each continuous channel in sqrt and in log1p domain (log so
    that ratios such as distance/steps or energy/steps are differences), HR (centred, scaled) + HR-present mask,
    12 binary channels, 4 time-of-day sin/cos channels (pooling would otherwise lose clock time) = 30 channels.
    Missingness: per-day context vector (19 NaN flags, 7 "channel all zero today" flags, 2 "sleep < 180 min" flags,
    log day index) is added as a bias after the first layer and concatenated to the day embedding. Zeros are NOT
    converted to missing by rule; the network gets the flags and decides.
D3. **Day encoder** = pointwise (k=1) MLP over channels (lets global mean pooling form soft histograms of
    per-minute states such as cadence bins) -> residual 1-D conv stages at 1, 5, 20, 60-minute resolution ->
    concat of global means (minute level, 5-min level), hourly mean+max -> 256-d day embedding. BatchNorm (keeps
    absolute levels; GroupNorm over time would normalise away a day's activity level).
D4. **Days -> person**: mean (+ std) of day embeddings over the participant's days, + log(n_days) and a 1-day flag,
    -> MLP -> all 32 items at once (multi-task). Training samples participants uniformly (not days: 10% of people
    own most days) and K random days per participant; prediction uses all days.
D5. **Losses**: binary BCE, regression MSE on standardised (0.5%-winsorised) target, ordinal items = softmax over the
    stored codes, score = expected code (codes are not in natural order, Spearman is against stored codes).
    Task weight = 1/(items in its domain) because the benchmark averages domains equally.
D6. **Evaluation protocol**: 5 participant-level folds of the TRAIN participants (cache/folds.csv, stratified by
    n_days bucket, seed 20261208). Development metric = benchmark skill of out-of-fold predictions of all 3,522
    train people, computed with score.py against the validation reference metrics (the reference model's metrics on
    the train folds are unknown, so the absolute level is only indicative; differences between runs are what count).
    Fixed epoch count, no per-fold early stopping. /data/validation is looked at only for few, recorded checks (§6).
D7. Weight EMA (0.995) is what gets evaluated/saved.

D8. **Label-free pre-training (participant-contrastive)**, src/pretrain_con2.py: batch of 192 participants with
    >= 2 days; two disjoint sets of 2 random days each; day embeddings mean-pooled per set, projected (MLP to 128-d),
    InfoNCE with temperature 0.1 in both directions; 48 one-day participants as extra negatives. 20k steps = 0.87
    GPU-h. Uses pids from days.parquet only, no labels, train participants only. Evidence: F7, F9.
    Consequence for evaluation: when the encoder was pre-trained on all train participants, hold-out folds were seen
    (unlabelled) in pre-training, so 5-fold CV is mildly optimistic; clean numbers come from f234->01 and validation.
D9. **Fine-tuning is short**: 8 epochs, lr 2e-3 one-cycle, K=6 days per participant per step, EMA. Evidence F9:
    30 ep 18.3, 15 ep 21.1/20.4, 8 ep 22.7/22.0, 5 ep 21.8, frozen encoder 20.3 (f234->01).
D10. **Final prediction = average of standardised scores of all networks** (per network: subtract mean / divide by
    sd of that run's out-of-fold scores on train people; constants stored in models.json). All days of a
    participant are used (F8).

## 4. Results table (CV = out-of-fold skill on train participants, %, see D6)
| run | what | CV skill | Demo | Med | Vitals | Mental | Sleep&life | GPU h |
|---|---|---|---|---|---|---|---|---|
| s01_base | v1 CNN, 30 ep, B48, K12, lr 2e-3, wd .05, drop .3, seed 0 | +15.68 | +44.2 | -0.1 | +28.4 | +2.7 | +3.2 | 0.32 |
| s05_base_seed1 | same, seed 1 (models saved) | +15.09 | +44.1 | -0.7 | +27.8 | +1.8 | +2.3 | 0.32 |
| s02_ep60 | 60 epochs | +14.11 | +42.4 | -1.1 | +28.9 | -1.1 | +1.5 | 0.65 |
| s08_ep20 | 20 epochs | +14.34 | +41.5 | +0.7 | +26.1 | +0.9 | +2.7 | 0.23 |
| s03_K32 | K=32 days per person per step | +14.67 | +43.8 | -0.8 | +26.8 | +1.7 | +1.8 | 0.45 |
| s09_K6 | K=6 | +15.99 | +45.8 | -0.4 | +29.9 | +1.5 | +3.2 | 0.29 |
| s04_nostd | pooling = mean only (no std over days) | +14.77 | +43.8 | -0.5 | +28.4 | +1.1 | +0.9 | 0.31 |
| s06_prof | + flattened hourly profile read-out (24x32) | +11.43 | +36.0 | -0.6 | +22.2 | -3.5 | +3.1 | 0.34 |
| s07_prof_tod | + profile + 8 clock-bin pooling of minute features | +12.22 | +37.1 | -0.9 | +21.2 | -2.0 | +5.6 | 0.36 |
| ens s01+s02 | average of standardised OOF scores | +17.35 | +47.6 | +0.1 | +31.3 | +2.7 | +5.1 | |
| ens s01..s04 | average of 4 runs | +17.47 | +48.3 | +0.3 | +31.1 | +3.2 | +4.5 | |
| DIAG hand features + HGB | NOT a candidate; ~190 per-person summaries, sklearn HistGradientBoosting, same folds | +12.19 | +45.2 | -3.9 | +17.3 | -6.6 | +8.9 | cpu |

| s10_K3 | K=3 | +16.35 | +46.6 | -0.7 | +30.3 | +1.6 | +3.9 | 0.26 |
| s11_K6_small | K=6, narrower encoder (48/64/96/128, emb 128) | +15.37 | +45.1 | -0.6 | +28.1 | +1.4 | +2.8 | 0.27 |
| s12_K6_drop | K=6, head dropout .5, encoder dropout .2 | +15.68 | +45.2 | +0.3 | +28.6 | +1.3 | +2.9 | 0.29 |
| s13_K6_lr1e3 | K=6, lr 1e-3 | +15.69 | +45.3 | -0.6 | +29.2 | +0.8 | +3.8 | 0.28 |
| s14_K6_wd | K=6, weight decay .3 | +15.97 | +45.2 | -0.4 | +29.9 | +1.9 | +3.3 | 0.30 |

Contrastive pre-training experiments. Protocol "f234->01": encoder pre-trained WITHOUT labels on train folds 2,3,4
only; supervised fine-tuning as usual; skill on held-out folds 0 and 1 (n=1411), which neither stage has seen.
Scripts: pretrain_con.py, train_sup2.py/train_sup3.py (= train_sup.py + --init/--enc_lr_mult/--freeze_enc).
| run | what | skill folds 0,1 | Demo | Med | Vitals | Mental | Sleep&life | GPU h |
|---|---|---|---|---|---|---|---|---|
| s09_K6 (scratch) | reference: same config, no pre-training, folds 0,1 only | +15.88 | +49.0 | -0.1 | +30.2 | -4.5 | +4.8 | |
| s01+s05 (scratch, 2-run ens.) | reference | +16.01 | +49.6 | -0.2 | +28.9 | -4.3 | +6.1 | |
| p01_con_f234 | pre-train 8000 steps, B=192 people, 2 days per view, temp .1 (top-1 0.994) | | | | | | | 0.35 |
| s15_K6_con_ft | p01 -> fine-tune 30 ep K=6 | +18.33 | +57.0 | +0.7 | +34.0 | -6.5 | +6.5 | 0.12 |
| s16_con_ft_K3 | p01 -> 30 ep K=3 | +18.60 | +56.5 | -0.0 | +36.4 | -8.4 | +8.6 | 0.11 |
| s18_con_ft_lowlr | p01 -> 30 ep, encoder lr x0.25 | +18.15 | +59.1 | +0.3 | +35.3 | -10.2 | +6.2 | 0.12 |
| s19_con_ft_ep15 | p01 -> 15 ep | +21.14 | +58.4 | +1.9 | +36.9 | -1.9 | +10.5 | 0.06 |
| p02_con_m1 / s20 | pre-train with 1 day per view, B=384 (top-1 0.967) -> 30 ep | +18.16 | +55.0 | +1.1 | +35.8 | -5.5 | +4.4 | 0.42+0.12 |
| p03_con_long / s21 | pre-train 20000 steps (top-1 0.999) -> 30 ep | +19.59 | +56.5 | +1.4 | +37.6 | -7.1 | +9.4 | 0.87+0.11 |

More f234->01 results (fine-tuning from p01 unless noted; 2 seeds a/b and their 2-run ensemble where given):
| run | what | skill folds 0,1 |
|---|---|---|
| s22_ft_frozen | frozen encoder, MLP head only, 15 ep | +20.30 |
| s23 / s30 | 8 ep, seeds 0 / 1 (BASE protocol) | +22.66 / +21.96, ens +23.12 |
| s24 | 15 ep seed 1 | +20.35 |
| s25 | 15 ep, encoder lr x0.25 | +21.33 |
| s26 | 15 ep, lr 5e-4 | +22.45 |
| s27 | 15 ep, K=3 | +20.86 |
| s31 | 8 ep, lr 5e-4 | +21.74 |
| s32 | 5 ep | +21.79 |
| s28 | p03 (20k-step pre-training) -> 15 ep | +21.71 |
| s29 | p02 (1 day per view) -> 15 ep | +21.59 |
| s33_p04 a/b | pre-training with channel-group dropout .25 and no day index (top-1 .83) -> 8 ep | +21.28 / +21.27, ens +22.17 |
| s34_p05 a/b | pre-training temperature 0.2 -> 8 ep | +22.20 / +20.67, ens +22.27 |
| s35_p06 a/b | wider encoder (96/128/192/256, emb 384) pre-trained 8k steps -> 8 ep | +22.31 / +21.83, ens +23.02 |
| s36_p07 a/b | 4 days per view, B=128 -> 8 ep | +20.85 / +21.06, ens +21.75 |
| s40 a/b | 8 ep + auxiliary contrastive loss (w=1) during fine-tuning (train_sup4.py) | +22.52 / +21.87, ens +22.80 |
| s41 a/b | 15 ep + aux contrastive | +21.85 / +22.07, ens +22.68 |
| s43 | 8 ep + aux contrastive w=0.3 | +23.12 |
| s44 | from scratch 30 ep + aux contrastive (no pre-training) | +14.73 |
| ens of 8 runs (s23,s30,s33-s35 a/b) | 4 different pre-trainings | +23.82 |
| ens s23+s30+s09 | adding a from-scratch run to the pre-trained pair | +22.42 (worse than +23.12) |

Full pipeline, encoder pA_con_all_s0 pre-trained on all train people (5-fold CV, mildly optimistic, D8):
| run | what | CV skill | Demo | Med | Vitals | Mental | Sleep&life | GPU h |
|---|---|---|---|---|---|---|---|---|
| pA_con_all_s0 | pre-training 20k steps, seed 0 (top-1 0.996) | | | | | | | 0.875 |
| fA_s0 / fA_s1 / fA_s2 | fine-tune 8 ep K=6, seeds 0/1/2 | +23.40 / +23.87 / +23.81 | 60.6-62.6 | 1.1-1.6 | 41.3-41.8 | 3.9-4.6 | 8.8-10.3 | 0.08 each |
| ens fA_s0..s2 | = deliverable v1 | +24.79 | +63.6 | +1.8 | +43.0 | +4.9 | +10.6 | |
| probe on pA (probe_cv.py) | ridge/logistic on frozen pooled embedding, alpha 1000 | +20.99 | +58.1 | -1.2 | +37.4 | +3.6 | +7.1 | |
| fA_s0 + 0.3 probe | mix | +24.48 | | | | | | |

Findings so far:
- F1. The network from scratch beats my quick hand-feature GBT on the same folds (15.7 vs 12.2), mainly on vitals
  (weight r=0.81, BMI r=0.72: active energy per step encodes body weight) and mental; it is behind on
  Sleep & lifestyle (work AP .900 vs .916, wake .215 vs .273, bedtime .231 vs .268).
- F2. Overfitting is the limit: 60 epochs worse than 30; fewer days per person per step (K=6) is not worse than 12/32.
- F3. Explicit clock-time read-out (flattened hourly profile) made things clearly WORSE (-4 points; more parameters
  in the read-out, overfits) although it slightly helps the sleep domain. Dropped.
- F4. Averaging runs gives +1.5 to +2 points over a single run -> the final model will be an ensemble.
- F5. Stacking (ridge/logistic on the 32 out-of-fold scores, src/stack_cv.py) does not help: 13.9-15.6 vs 17.5 raw
  for the 4-run ensemble; 50/50 mixes also below raw. Dropped.

- F6. Hyper-parameters of the from-scratch network (width, dropout, lr, weight decay) all land within noise
  (15.4-16.0); fewer days per person per step is mildly better (K=32 14.7, K=12 15.4 avg of 2, K=6 16.0, K=3 16.4).
- F7. **Participant-contrastive pre-training helps a lot**: +2.5 points with the same 30-epoch fine-tuning, +5 with
  15-epoch fine-tuning (21.1 vs 15.9), on folds never seen by pre-training. Demographics +8, vitals +6, sleep +5.
  Longer pre-training (20k steps) is a little better than 8k. Reason it works (my reading): "which person is this
  day from" forces the encoder to represent stable person traits (stride, heart-rate level, timing habits), which
  is what the 32 items are about, and it can use all 661k days, while the labels only cover 3.5k people.
- F8. Prediction-time aggregation (src/eval_agg.py on s10_K3): pooling ALL days once is best (16.35); averaging
  over random groups of 3-30 days is identical (16.3); using only the first 7/30/100 days is worse (12.4/14.4/15.3),
  last 30 days 15.4. So predict.py uses all days.

- F9. Fine-tuning protocol after pre-training: the less the encoder is changed the better, down to ~8 epochs
  (table above). Even a frozen encoder with an MLP head (20.3) or ridge/logistic probes (21.0 in 5-fold CV) beats
  the from-scratch network (15.9). Lower lr / encoder-lr multipliers at 15 epochs recover part of the gap.
- F10. Pre-training variants (1/2/4 days per view, temperature .1/.2, channel-group dropout, wider encoder, 8k vs
  20k steps) all land within about +-1 of each other: the method is robust, none is clearly better than the base.
- F11. Auxiliary contrastive loss during fine-tuning: neutral at 8 epochs, makes 15 epochs as good as 8, useless
  without pre-training (batch of 48 people is too small a contrast).
- F12. Ensembles: 2 seeds +1 point, 8 runs from 4 pre-trainings +1.5 over a single run; adding from-scratch
  networks to pre-trained ones hurts. Linear probes mixed in (weight .3) act like one more seed, no more.

- F13. Fine-tuning variants on top of the base protocol, f234->01, 2-seed ensembles (base = +23.12): linear-probe-
  then-fine-tune (3 frozen + 8 epochs) +23.00; same with encoder lr x0.3 +22.16; uniform task weights +21.48;
  sqrt weights +22.36; no cohort-share factor +22.06; mean-only pooling +22.66. Nothing beats the base -> kept.
- F14. Participant-identity CLASSIFICATION pre-training (cosine softmax over all 2,111 participants of folds 2,3,4,
  src/pretrain_cls.py, run p08) is worse than InfoNCE: +20.57 (2-seed ens) vs +23.12. Dropped.
- F15. A second pre-trained encoder (pB, seed 1) adds more than more fine-tuning seeds: fA_s0+fA_s1 +24.49,
  fA_s0+fB_s0 +24.91; fA x3 +24.79, fB x3 +25.28, all six +25.68 (5-fold CV). -> final ensemble = several
  encoders x 1 fine-tuning run each (prediction time limits the count to about 30 networks).
- F16. By record length (OOF of fA x3): with a single day BMI r=.80, weight r=.85, sex AP .95 already; age needs
  days (r=.46 with 1 day, .59 with 2-7, .66 with 8-49, .77 with 50+).
- F17. Stacking re-tested on the 6-run pre-trained ensemble (src/stack_cv.py): 24.1-25.1 alone, 50/50 with raw
  25.2-25.9 vs raw 25.68: no reliable gain overall (it helps LDL/total cholesterol/HDL by .02-.08, hurts most
  others slightly). An item-by-item look showed that for rare/small-cohort items another item's score column is
  often "better" than the own one (e.g. LDL from the wake-time score, probably via country), but picking those from
  31 alternatives is selection noise. Not used.

- F18. More pre-training settings in f234->01 (2-seed ens; base +23.12): temperature 0.05 +22.78; batch 384 people
  +22.93. With F10: temperature .05/.1/.2, batch 192/384, 1/2/4 days per view, 8k/20k steps, wide encoder all
  give the same within noise. The plateau is not a pre-training hyper-parameter issue.
- F19. Transformer day encoder (pointwise MLP -> 10-minute patch tokens -> 4 pre-norm layers d=192, model.py
  DayEncoderT, pre-training p11_T with src/pretrain_con3.py): needs lower fine-tuning lr (2e-3: +19.34; 1e-3:
  +21.78; 4e-4: +20.83; 1e-3 with encoder x0.3: +21.64) and stays below the CNN (+23.12). Added to the CNN pair it
  gives +23.72/+23.87, the same as adding another CNN pre-training (+23.63/+23.82), at higher cost. Not used.
- F20. Encoders pC, pD: fC_s0 +24.37, fD_s0 +23.79 (5-fold CV). Ensembles: 4 encoders x 1 run +25.65; all 8 runs
  (fA x3, fB x3, fC, fD) +25.90. Gains are saturating near +26 in CV.

- F21. Encoders pE, pF: fE_s0 +24.10, fF_s0 +23.76. Ensemble of 6 encoders x 1 run (= v2) +25.94 in CV; all 10
  runs +26.05: saturated, so v2 keeps 30 networks.
- F22. ABLATIONS (clean f234->01, 8k-step pre-training and fine-tuning both with the ablated input, 2-seed
  ensemble; baseline +23.12 with Demo +63.1, Vitals +38.8, Sleep +12.8; BMI r .834, weight r .868, age r .636):
  | input | skill | Demo | Med | Vitals | Mental | Sleep | BMI r | weight r | age r | sex AP |
  |---|---|---|---|---|---|---|---|---|---|---|
  | full minute resolution (baseline) | +23.12 | +63.1 | +1.4 | +38.8 | -0.5 | +12.8 | .834 | .868 | .636 | .967 |
  | 5-minute block means | +22.30 | +61.3 | +1.8 | +36.0 | -0.5 | +13.0 | .803 | .845 | .632 | .964 |
  | 60-minute block means | +20.22 | +57.3 | +1.4 | +31.0 | -0.9 | +12.4 | .768 | .827 | .613 | .958 |
  | watch active energy blanked | +11.85 | +56.2 | +1.2 | -6.0 | -1.7 | +9.5 | .332 | .351 | .622 | .955 |
  | watch heart rate blanked | +22.39 | +60.0 | +1.0 | +40.4 | -0.7 | +11.2 | .846 | .880 | .620 | .962 |
  | all watch channels blanked (watch steps, distance, HR, energy) | +3.30 | +29.4 | -2.6 | -14.8 | -2.9 | +7.3 | .287 | .210 | .531 | .905 |
  | sleep + workout channels blanked | +23.42 | +63.7 | +2.0 | +41.0 | -1.1 | +11.6 | .839 | .881 | .642 | .967 |
  | iPhone channels blanked | +20.97 | +53.8 | +2.2 | +40.7 | -2.2 | +10.4 | .840 | .887 | .618 | .950 |
  -> minute resolution is worth about 1 point over 5-minute and 3 points over hourly inputs (supports D1).
  -> **The vitals result rests on the watch's active-energy channel**: the device computes active calories from
  the body weight the user entered, so the network largely reads weight (and with it BMI) back from the calorie
  stream. Without that channel BMI r falls from .83 to .33 and the vitals domain from +39 to -6. Must be stated
  in the paper; it applies to every method that uses this channel.
  -> Heart rate alone matters little (-0.7, within noise); the 12 sleep/workout channels contribute nothing
  measurable (+0.3), even for the wake/bed-time items; phone channels are worth about 2 points (sex, age);
  with the phone alone (no watch channels) the skill is +3.3.
  Follow-up on weight (OOF of v2, train): people with any energy data (85%) weight r=.922, BMI r=.880; people
  without: r=.16 / .04. No simple statistic of the energy stream explains it (calories per step r=.58, idle-minute
  median energy r=.24 with weight), the network learns a joint relation. Weight r is the same (.86 on folds 0,1)
  for base, wide, transformer and frozen encoders -> ceiling of the data (entered vs. survey weight), not of the model.
- F23. Uncertainty (bootstrap over train participants, 300 resamples, notes/bootstrap_cv.json): CV skill of v2
  +25.94, sd 0.73, 95% [+24.7, +27.4]; single pre-trained run +23.40 (sd 0.76); from scratch +15.99 (sd 0.89).
  Paired differences: pre-trained single - scratch = +7.4 (sd 0.6); v2 - single = +2.5 (sd 0.3).
  Scoring v2 on random 619 train participants (validation size): mean +26.7, sd 2.2, 95% [+22.5, +31.0]: the
  validation number has about +-2 points of sampling noise, and small samples read ~0.8 higher than n=3,522.
- F24. vigorous_act target transform (ridge probe on pA embedding): raw .22-.23, clipped .23-.24, log1p .23,
  sqrt .24 Pearson with the raw label -> no reason to change the winsorised-raw target.

- F25. Single-day participants as contrastive anchors (src/pretrain_con4.py, run p12_blocks: two views =
  complementary halves of the day's 2-hour blocks; other days block-masked with p=.3), f234->01, 2-seed ens:
  +22.70 vs base +23.12 overall; on 1-day participants +12.79 vs +13.28; on <= 7-day participants +19.46 vs
  +18.99. No gain -> not adopted.

## 5. Running now / next
- Nothing is running. Next step: `finish`.
- Not tried (ideas for later work): masked-reconstruction pre-training; a sequence model over consecutive days
  (weekday structure, day index mod 7); self-distillation of the ensemble with pseudo-labels for participants who
  lack an item's label; fine-tuning on all training participants without a hold-out fold.
- Folder map: src/ (all scripts; batch*.sh are the exact job command files), runs/<run>/ (script copies, config,
  log, out-of-fold scores, weights), runs/_stderr/, runs.csv, notes/ (diag_handfeat_cv.json, bootstrap_cv.json),
  cache/ (uint8 minute caches, folds.csv, diagnostic tables), jobs/ (runner logs), final/ (deliverable).

## 6. Validation looks (each look recorded)
| when | what was in /work/final | validation skill | Demo | Med | Vitals | Mental | Sleep&life |
|---|---|---|---|---|---|---|---|
| 12-08 03:44 | v0: s05_base_seed1, 5 fold nets | +18.16 | +42.5 | +1.3 | +33.4 | +7.8 | +5.8 |
| 12-08 12:09 | v1: fA_s0..s2 (contrastive pre-training + 8-ep fine-tuning), 15 nets | +26.31 | +58.5 | +2.8 | +47.4 | +9.1 | +13.8 |
| 12-08 22:15 | v2: fA..fF _s0 (6 pre-trained encoders x 5 folds), 30 nets | +27.26 | +58.8 | +3.7 | +48.1 | +10.4 | +15.4 |

| at finish | v2 again (same 30 networks; the `finish` tool re-runs the acceptance check) | expected +27.26 (see final message) | | | | | |
