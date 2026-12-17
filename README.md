# A language model working alone designs and trains a neural network for consumer wearable data

Code, session record and manuscript sources of the study with this title (Neven Pičuljan; manuscript, not yet peer
reviewed).

One large language model, Claude Fable 5.2 (`claude-fable-5-2`), worked alone for one unattended session in an
offline sandbox on a laptop with a 6 GB graphics card. It was given a written brief, seven tools, and the training and
validation data of the OpenMHC benchmark: minute-level iPhone and Apple Watch data of the My Heart Counts study with
32 prediction tasks. It designed, trained and delivered a neural network. The delivered model was frozen by file
hashes and run once on the test participants, whose data had never been in the sandbox.

| | |
|---|---|
| Test skill against the benchmark's linear reference | **+27.6%** (95% CI +25.3 to +29.4); 1,762 participants, 32 tasks |
| Best published method on the same participants (LSM-2) | +16.5%; difference +11.1 points (+9.4 to +12.8) |
| Place among nine methods | first overall; best on 21 of 32 tasks |
| The session | 24.3 hours, 119 model turns, 159 tool calls, 123 training runs, 24.0 GPU-hours as counted by the harness, US$14.09 of model usage |
| The delivered model | 30 small 1-D convolutional networks, pre-trained without labels to recognise which days belong to the same participant |

The model's own ablations traced its accurate predictions of body weight and body-mass index to the watch's
active-energy channel, which the device calculates from the weight the user entered: probably a shortcut open to any
method. The model showed no clear gain for medical conditions. The manuscript is `paper/main.pdf`; the brief is
`prompts/nn_system_v1.md`; the tools, the model's notebook and the audit of the record are in `paper/supplement.pdf`.

## What is here

The folders mirror the author's working folder, so the paths in the scripts and in the record are valid as they
stand. Inside the sandbox the model saw `data/derived/nn_session/work` as `/work` and the data as `/data`.

| Path | Content |
|---|---|
| `prompts/nn_system_v1.md` | The brief: the only instruction the model received. |
| `src/nn_agent.py`, `src/nn_session.sh` | The harness that ran the session (tools, sandbox, budgets, record) and its launcher. `nn_agent.py` is the file that ran: its SHA-256 is in `session.json`. |
| `src/build_nn_raw.py`, `src/nn_info.py`, `src/openmhc_data.py` | Preparation: copy the benchmark's minute-level arrays bit for bit into flat files; write the data dictionary, the task table and the validation scorer. |
| `src/nn_test_predict.py`, `src/score_predictions.py`, `src/mhc_scoring.py` | Evaluation: freeze the deliverable, run it once on the test arrays, score it with the benchmark's formula next to the eight published methods. |
| `src/linear_baseline.py`, `src/linear_reference_validation.py` | The author's re-implementation of the benchmark's linear reference, scored on the test participants; and the script that recomputes its metrics on the validation participants, the reference values of the task table, and checks them against that table (all 32 agree to four decimals). On the test participants the re-implementation's metric of every task equals the published one at the three decimals given there (`paper/generated/part_validation.json`). |
| `src/minute_features.py` | Minute-level measures per participant-day; the manuscript uses them only to find the participants without energy data. |
| `data/derived/nn_session/info/` | What the model was given besides the arrays: data dictionary, task table, scorer, manifest. The missing and non-zero shares of the channels in the data dictionary are pooled over the training, validation and test days. |
| `data/derived/nn_session/run1/` | The record of the session: `transcript.jsonl` (every model turn with its reasoning summary, every tool call and result), `progress.log`, the four acceptance checks, `FREEZE.json`, `frozen_final/` (the deliverable without weights), `test/` (log and result of the single test run). |
| `data/derived/nn_session/work/` | Everything the model wrote: `NOTEBOOK.md`, `runs.csv`, its scripts (`src/`), every job (`jobs/`), and one folder per training run with script, configuration, log and scores (`runs/`). |
| `results/` | Test skill by method and per task, the benchmark's published metrics (Table 27 of the OpenMHC paper, transcribed), the package list of the sandbox, the log of the array build. |
| `paper/` | Manuscript and supplement (LaTeX sources and PDFs), the generated numbers, tables and charts, and the scripts that compute them (`paper/analysis/`). |
| `tools/` | `make_public_copy.py` built this copy from the private working folder; `check_public_copy.py` checks it; `make_id_maps.py` rebuilds the private id maps. |
| `PUBLIC_COPY.json`, `MANIFEST.sha256` | Report of the build of this copy (what was edited, what was left out), and the SHA-256 of every file. |

## What is not here, and what was removed

The OpenMHC data are released under a research use agreement that forbids passing any part of them on. This copy
therefore holds no participant-level data, and `tools/check_public_copy.py` checks that.

Left out:

- the data: arrays, labels, the maps between anonymous and OpenMHC participant ids, cached arrays;
- per-participant output: the predictions for the test and validation participants and the out-of-fold scores of the
  training runs;
- the trained weights (their SHA-256 hashes are in `FREEZE.json`). `frozen_final/train.py` re-runs the twelve runs
  that produced them, which took 5.8 GPU-hours in the session. It has not been run from scratch, and GPU training is
  not repeatable bit for bit;
- the harness's full copies of long command outputs (`work/.calls/`), temporary files, and the raw list of API
  messages, which holds the same content as the transcript;
- the harness's console output (`results/nn_session.log`), which is identical to `run1/progress.log`;
- other scripts of the author. What this study uses from them is in `src/mhc_scoring.py` and `src/run_claude.py`.

Removed from files that are here (`PUBLIC_COPY.json` has the counts; a removed value is replaced by `[removed]`
unless stated otherwise below):

- values that belong to a single participant, in seven tool results: the largest value of each channel in a sample
  of days, the lowest and highest heart rate in that sample, the lowest and highest value of each of the nine
  continuous labels, the smallest number of labels of a participant, the longest record of each split, and the
  number of days of the one validation participant on which the model tested its prediction script;
- the 99.9th percentile of flights climbed in the same sample of days, which fewer than ten participants reach;
- the same kind of value where the model repeated it: one sentence of its reasoning and one sentence of its notebook
  (in `NOTEBOOK.md` and in the tool call that wrote it);
- the longest record of each split in `info/DATA_DICTIONARY.md`;
- the clipping bounds of the nine continuous labels in every copy of `tasks.json` (set to `null`). They are the
  0.5th and 99.5th percentiles of the training participants, and for five labels fewer than ten participants lie
  beyond a bound. `src/common.py` of the deliverable recomputes them from the training labels;
- three counts of cases below ten in `paper/generated/numbers.json` and `part_test.json` (set to `null`; nothing in
  the manuscript uses them);
- four folder paths of the author's computer (replaced by `<project>`);
- the `signature` field of the 90 reasoning blocks in the transcript, which is opaque data of the API and not text
  (dropped without a mark).

Percentiles were kept where at least ten participants have a value at or beyond them (checked on the sample of
days that the model summarised; for the 0/1 channels every percentile is 1). A transcript record whose text was
edited carries a `public_copy` field that says so; a record that only lost a signature carries none.

## Files that differ from the ones used in the study

Everything else is byte for byte the file of the study: the build script copies it unchanged and compares the
hashes that the session recorded.

- `src/score_predictions.py` and `paper/analysis/make_numbers.py` import their helpers from `src/mhc_scoring.py`.
  In the author's folder the same definitions sit in three other scripts; `mhc_scoring.py`
  holds their exact source text. Run on the saved test predictions, the public scoring code gives the saved result
  tables exactly. Supplementary Table S2 lists the hashes and last-change times of the author's files, and
  `PUBLIC_COPY.json` repeats them.
- `src/run_claude.py` holds only the function that reads the API key (the original is a longer
  script that is not part of the paper; `nn_agent.py` imports that one function from it).
- `src/nn_session.sh` takes the path of the key file from the environment variable `NN_KEY_FILE`.
- `src/build_nn_raw.py`: the comment that describes the participant ids is reworded; the code is unchanged.
- `tasks.json`, `NOTEBOOK.md`, `DATA_DICTIONARY.md`, `transcript.jsonl` and one job log: the removals listed above.
  The copy of `tasks.json` in `frozen_final/` therefore no longer has the hash that `FREEZE.json` records for it;
  the other files of `frozen_final/` here have theirs.
  Because of them the hash of `frozen_final/tasks.json` differs from the one in `FREEZE.json`.

## Reproducing

**The PDFs** need no data. They are built from the files in `paper/generated/` and `paper/figures/`:

    cd paper && make            # main.pdf and supplement.pdf, with Tectonic

**The numbers, tables and charts** (`make numbers` in `paper/`) need the private inputs below, the minute-level
measures and the per-participant output of the session, which are not here. The minute-level measures are written by

    .venv/bin/python -I src/minute_features.py data/openmhc_full data/openmhc_full_minute

With access to the data the output of the session can be made again by retraining (`frozen_final/train.py`),
predicting (`src/nn_test_predict.py`) and scoring (`src/score_predictions.py`), but not bit for bit, so small
differences from the published numbers are to be expected. `frozen_final/train.py` expects the sandbox's folders
(`/data`, `/work`); it takes longer than the harness's four-hour limit for one job, skips runs that have finished and
resumes an interrupted pre-training from its checkpoint. Where the scripts of `paper/analysis/` need something of the
author's folder that is not here (finish times of the runs, the length of the unedited tool results, the hashes of
Supplementary Table S2), they read it from `PUBLIC_COPY.json`. The reference values of the task table are checked by

    .venv/bin/python -I src/linear_reference_validation.py data/openmhc_full data/openmhc_full_sensors

**The session** was run as follows, on Linux with systemd, bubblewrap and an NVIDIA GPU. The first environment is for
the harness (`requirements-harness.txt`), the second is the one inside the sandbox
(`results/nn_env_requirements.lock.txt`); both use Python 3.13.

    .venv/bin/python -I tools/make_id_maps.py data/openmhc_full
    .venv/bin/python -I src/build_nn_raw.py data/openmhc_full data/openmhc_full_minute
    .venv/bin/python -I src/nn_info.py
    NN_KEY_FILE=/path/to/key-file src/nn_session.sh start
    .venv/bin/python -I src/nn_test_predict.py data/derived/nn_session/run1 data/derived/nn_session/work
    .venv/bin/python -I src/score_predictions.py data/openmhc_full data/derived/nn_session/run1/test/pred_test.csv test --name fable_nn

A new session will not repeat this one: the model's output is sampled, and it may choose a different design. The
record of the session that the manuscript reports is in `run1/` and `work/`. These steps have not been re-run from
a clean copy of this repository. Checked for this copy: the PDFs build from it, the scoring code gives the saved
tables, and `make_id_maps.py` gives the author's three maps row for row.

## Known limitations of the harness

- It runs outside the sandbox and reads or writes some files of the model's writable work folder (job logs, the run
  table, the prediction file of an acceptance check) without guarding against symbolic links. The model created
  none: no tool call creates a link, and the work folder holds none.
- The test run compared the hashes recorded at the freeze with those of the accepted deliverable but did not hash the
  frozen files again before running them. Hashed again after the study, all 44 files of `frozen_final/`, weights
  included, match `FREEZE.json`.
- The guard against a second test run is the existence of `test/pred_test.csv`. `test/log.txt` and `test/run.json`
  are rewritten by every call of the prediction step, so a failed call that wrote no predictions would leave no
  trace there; the author's AI coding assistant ran the freeze and the test run (one call each) at the author's
  direction, and its record shows no other call. `test/run.json` was written by the prediction step; after scoring,
  a command of that assistant added the hash of the prediction file, the test skill and its interval, and the names
  of the scorer and of its result files.
- It enforced a cap of US$97 of model usage, against US$100 in the brief (it starts no turn within US$0.75 of the
  cap), and appended its status line to the last tool result of each turn, not to every result as the brief says.
  The 100 GB limit of the work folder is checked before each file write and job start, not during shell commands.
  The acceptance check returned the metric of every task as well, beyond what its tool description says.

## Private inputs

Needed to run the scripts, and not in this repository:

| Path | What it is |
|---|---|
| `data/openmhc_full/` | The OpenMHC release (Harvard Dataverse, version 1.4, https://doi.org/10.7910/DVN/XNBITM; the bundle named `full`), under the provider's research use agreement. |
| `data/openmhc_full_minute/` | Its minute-level store (`processed/daily_hf`). |
| `data/openmhc_full_sensors/` | Its hourly store (`processed/daily_hourly_hf`), for the linear reference. |
| `data/openmhc_leaderboard/downstream/<method>.parquet` | The benchmark's released test predictions of its eight methods. |
| `data/derived/labeltrained/train_index.csv`, `data/derived/requests_zs_v0.2_full/{validation,test}_index.csv` | Maps from the anonymous ids (`tr`, `va` or `te` and five digits) to OpenMHC user ids. `tools/make_id_maps.py` writes them. |
| `data/derived/labeltrained/upload/task_sheet.csv` | The task table as another script of the author wrote it: `info/task_sheet.csv` of this repository plus a column `label_column`, which `src/nn_info.py` drops. |
| `results/linear_baseline_full.csv` | The output of `src/linear_baseline.py` (per-task test metrics of the re-implemented linear reference, with counts of cases). `paper/analysis/make_numbers.py` checks its metrics against the published ones and writes them to `paper/generated/part_validation.json`. |

The folder names `labeltrained` and `requests_zs_v0.2_full` are the author's working names and were kept so that
the scripts are the ones that ran.

## Licence

- Code (`src/`, `tools/`, `paper/analysis/` and the code under `data/derived/nn_session/`): MIT licence, see `LICENSE`.
- The record of the session and the other texts and tables (`prompts/`, `results/`, the files under
  `data/derived/nn_session/` that are not code): Creative Commons Attribution 4.0
  (https://creativecommons.org/licenses/by/4.0/).
- The manuscript and its figures (`paper/`, except `paper/analysis/`): all rights reserved until publication.
- `results/openmhc_paper_table27.csv` holds numbers published by the authors of OpenMHC.

Nothing in this repository gives any right to the OpenMHC data.

## Citing

Please cite the manuscript (reference to be added on publication) and the benchmark: Schuetz et al., "OpenMHC:
Accelerating the science of wearable foundation models", NeurIPS 2026 Evaluations & Datasets track
(https://doi.org/10.48550/arXiv.2607.16235).
