# Final summary

The final model scores **+27.26% validation skill** against the benchmark's linear reference, and the acceptance check passed with `predict.py` running in 227 s on the validation split. With only 619 validation participants this number carries about ±2 points of sampling noise. The same model scores +25.9% in cross-validation on the training participants.

## What was built

The model is an ensemble of 30 small neural networks (0.9 million parameters each) that read the raw minute-level data and output one score per participant for each of the 32 items.

- **Input.** Each day is kept at full one-minute resolution and re-coded into a compact 8-bit form, so that the 72 GB training array fits in memory and days can be sampled at random. The network sees each channel in square-root and log scale, heart rate with a "present" mask, the sleep and workout flags, clock time, and per-day flags for missing or empty channels.
- **Day encoder.** A per-minute layer mixes the channels, followed by 1-D convolutions at 1-, 5-, 20- and 60-minute resolution, giving one 256-number embedding per day.
- **From days to a person.** The mean and standard deviation of the embeddings over all of a participant's days, plus the log of the number of days, feed a small multi-task head for all 32 items.
- **Training.** The day encoder is first pre-trained without labels to recognise that two sets of days belong to the same participant and not to others in the batch. It is then fine-tuned briefly (8 epochs) on the labels of the training participants.
- **Ensemble.** Six pre-trained encoders (different seeds), each fine-tuned on five participant folds, give the 30 networks; their standardised scores are averaged.

All weights, constants and design choices come from the training participants. The validation split was scored four times, each time on a complete deliverable and never to choose between candidates. The first three were progress checks on successive deliverables; the fourth was the final acceptance run on the unchanged third model.

## Validation skill by domain

| Domain | Skill |
|---|---|
| Demographics | +58.8 |
| Medical conditions & risk | +3.7 |
| Vitals & blood biomarkers | +48.1 |
| Mental well-being | +10.4 |
| Sleep & lifestyle | +15.4 |
| **Overall** | **+27.26** |

Selected items: age r = 0.61, sex average precision 0.96, body weight r = 0.91, BMI r = 0.87.

## Caveat that belongs in the paper

The strong weight and BMI results rest on the Apple Watch active-energy channel, most likely because the watch computes calories from the body weight the user entered; that explanation is my assumption, not something I verified. An ablation on training participants shows the dependence:

| Input | Skill (held-out training folds) | BMI r |
|---|---|---|
| Full input | +23.1 | 0.83 |
| 5-minute block averages | +22.3 | 0.80 |
| 60-minute block averages | +20.2 | 0.77 |
| Watch heart rate blanked | +22.4 | 0.85 |
| Sleep and workout channels blanked | +23.4 | 0.84 |
| iPhone channels blanked | +21.0 | 0.84 |
| Watch active energy blanked | +11.9 | 0.33 |
| All watch channels blanked | +3.3 | 0.29 |

Without the energy channel the vitals domain falls from +39 to −6. This is largely the device's own weight-dependent calorie estimate being read back, not body weight inferred from movement. It applies to any method that uses this channel.

## Cost

About 24 of the 48 GPU-hours were used. Reproducing the final weights takes about 5.8 GPU-hours on the RTX 2060 with `python /work/final/train.py`. Prediction on the test split should take about 11 minutes.

## What helped

- **Label-free pre-training** was the decisive step: +7.4 points over the same network trained from scratch (bootstrap sd 0.6).
- **Short fine-tuning** beat long fine-tuning: 8 epochs gave about +22 on held-out training folds, 30 epochs about +18.
- **Averaging networks** from different pre-trained encoders added about +2.5 over a single run.

## What did not help

- **From-scratch tuning:** longer training, different width, dropout, learning rate and weight decay all landed within noise; an explicit hour-by-hour read-out made things clearly worse.
- **Pre-training variants:** different temperature, batch size, days per view, more steps, a wider encoder, blanking channel groups, and making single-day participants positives all landed within noise. Classifying participant identity over all participants was worse.
- **Other architecture:** a transformer day encoder scored below the CNN and added no more to the ensemble than another CNN.
- **Fine-tuning variants:** freezing the encoder first, different task weights, and a contrastive loss kept on during fine-tuning gave no gain.
- **Read-outs on top:** a second-stage ridge or logistic model on the 32 scores, and linear probes on the frozen encoder, gave no reliable gain.
- **Prediction-time choices:** using only a participant's first or last days was worse than using all days.

A reader should start with `/work/NOTEBOOK.md` (every decision with its evidence and all result tables) and `/work/final/README.md`; per-run scripts, logs and scores are under `/work/runs/` and listed in `/work/runs.csv`.