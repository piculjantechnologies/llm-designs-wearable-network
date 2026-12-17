#!/usr/bin/env python3
"""Build the public copy of the project from the author's private working folder.

The private folder holds participant-level data of OpenMHC, which may not be redistributed. This script copies only
what can be public, applies the removals listed in README.md ("What is not here, and what was removed"), and stops
if any check fails. It prints counts only.

It contains no participant value. Every removal is defined by position (a column of a table, the two ends of a list
of quantiles) or by wording, never by the value itself, and the removed values are not written anywhere.

Usage (from the repository root):
    python -I tools/make_public_copy.py /path/to/private/apple_llm
    python -I tools/check_public_copy.py /path/to/private/apple_llm
"""
import ast, hashlib, json, os, re, shutil, sys, time

if len(sys.argv) != 2:
    sys.exit(__doc__)
SRC = os.path.abspath(sys.argv[1])
DST = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS = "data/derived/nn_session"
RM = "[removed]"
EDITS, LEFT_OUT, WRITTEN = {}, {}, []


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(rel):
    with open(os.path.join(SRC, rel), "rb") as f:
        return f.read()


def write(rel, data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    p = os.path.join(DST, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)
    WRITTEN.append(rel)


def edit(key, n=1):
    EDITS[key] = EDITS.get(key, 0) + n


def need(cond, msg):
    if not cond:
        sys.exit("STOP: " + msg)


# ---------------------------------------------------------------------------------------------- folder paths
# Absolute paths of the author's computer are replaced by placeholders. They are taken from the command line and the
# environment, so that this script does not contain them.
HOST = sorted({SRC: "<project>", os.path.dirname(SRC): "<project-parent>", os.path.expanduser("~"): "<home>"}.items(),
              key=lambda kv: -len(kv[0]))


def no_host(s, key):
    for a, b in HOST:
        if a in s:
            edit(key, s.count(a))
            s = s.replace(a, b)
    return s


# ---------------------------------------------------------------------------------------------- tool results
# Single-participant values in what the tools returned to the model: the largest or smallest value of something is one
# participant's value. Each rule finds its place by the surrounding text and replaces the value by "[removed]".
def cut_ends(inner, sep, first, last, key):
    """inner: the text between the brackets of a printed list of quantiles. Replaces its first and/or last element."""
    parts = [p.strip() for p in (inner.split(sep) if sep else inner.split())]
    need(len(parts) >= 3, "a printed list of quantiles is shorter than expected")
    for i, on in ((0, first), (len(parts) - 1, last)):
        if on and parts[i] != RM:
            parts[i] = RM
            edit(key)
    return ((sep + " ") if sep else " ").join(parts)


def rule_record_length(t):
    """Data dictionary: the column 'max' of the table of days per participant (the longest record of each split)."""
    if "| max |" not in t:
        return t
    ls = t.split("\n")
    for i, l in enumerate(ls):
        if l.startswith("| split |"):
            need(l.split("|")[9].strip() == "max", "the record-length table has an unexpected layout")
        if re.match(r"\| (train|validation) \|", l):
            c = l.split("|")
            need(len(c) == 13, "the record-length table has an unexpected number of columns")
            if c[9].strip() != RM:
                c[9] = f" {RM} "
                ls[i] = "|".join(c)
                edit("longest record of a split (data dictionary table, column 'max')")
    return "\n".join(ls)


# Channels whose 99.9th percentile in that sample is reached by fewer than ten participants. Checked by the author on
# the sample of days that the model summarised: flights climbed only (seven participants); every other percentile of
# the table is reached by at least ten participants, or is 1 for a 0/1 channel.
FEW_AT_Q999 = ("iphone_flights",)


def rule_channel_max(t):
    """Table of the non-zero minute values of each channel in a sample of days: its last column, 'max', and the 99.9th
    percentile (column 'q999') of the channels in FEW_AT_Q999."""
    ls = t.split("\n")
    ncol = None
    for i, l in enumerate(ls):
        if re.search(r"^\s*ch\s+nan\s+dayAllNaN\b.*\bmax\s*$", l):
            ncol = len(l.split())
            need(l.split()[-2] == "q999", "the channel table has an unexpected layout")
            continue
        if ncol is None:
            continue
        tok = l.split()
        if len(tok) == ncol + 1 and tok[0].isdigit():
            if tok[-1] != RM:
                ls[i] = re.sub(r"\S+\s*$", RM, ls[i])
                edit("largest value of a channel in a sample of days (table column 'max')")
            if tok[1] in FEW_AT_Q999 and tok[-2] != RM:
                ls[i] = re.sub(r"\S+(\s+\S+\s*)$", lambda m: RM + m.group(1), ls[i])
                edit("99.9th percentile of flights climbed in a sample of days (fewer than ten participants reach it)")
        else:
            ncol = None
    return "\n".join(ls)


def rule_quantile_lists(t):
    t = re.sub(r"(hr quantiles bpm \[)((?:\[removed\]|[^\]])*)(\])", lambda m: m.group(1) + cut_ends(
        m.group(2), None, True, True, "lowest or highest heart rate in a sample of days") + m.group(3), t)
    t = re.sub(r"(\bq=\[)((?:\[removed\]|[^\]])*)(\])", lambda m: m.group(1) + cut_ends(
        m.group(2), ",", True, True, "lowest or highest value of a continuous label") + m.group(3), t)
    t = re.sub(r"(label-count per person quantiles \[)((?:\[removed\]|[^\]])*)(\])", lambda m: m.group(1) + cut_ends(
        m.group(2), ",", True, False, "lowest number of labels of a participant") + m.group(3), t)
    t = re.sub(r"(vigorous_act: share zero \S+ quantiles \[)((?:\[removed\]|[^\]])*)(\])", lambda m: m.group(1) + cut_ends(
        m.group(2), None, False, True, "highest value of a continuous label (second occurrence)") + m.group(3), t)
    return t


def rule_few_participants(t):
    """Prediction runs on fewer than ten participants: the number of days is theirs alone."""
    key = "number of days of one validation participant"
    for k, n in {(m.group(1), m.group(2)) for m in re.finditer(r"predicted (\d+) participants, (\d+) days", t)}:
        if int(k) >= 10:
            continue
        t, a = re.subn(rf"(predicted {k} participants, ){n}( days)", rf"\g<1>{RM}\g<2>", t)
        t, b = re.subn(rf"(?m)^{k} {n}$", f"{k} {RM}", t)
        edit(key, a + b)
    return t


RESULT_RULES = (rule_record_length, rule_channel_max, rule_quantile_lists, rule_few_participants)

# ---------------------------------------------------------------------------------------------- what the model wrote
NOTEBOOK_RANGES = re.compile(r"steps up to ~[\d,]+/min,\s+distance up to ~[\d,]+ m/min, HR [\d.]+-[\d.]+ beats/s "
                             r"\([\d]+-[\d]+ bpm\), energy up to ~[\d,]+ cal/min\.")
NOTEBOOK_NEW = "[observed ranges of steps, distance, heart rate and energy removed from this copy]."
ONE_PERSON_DAYS = re.compile(r"(just one participant, with )[\d,]+( days)")


def model_text(s, where):
    s, n = NOTEBOOK_RANGES.subn(NOTEBOOK_NEW, s)
    if n:
        edit(f"sentence with the observed extremes of four channels ({where})", n)
    s, n = ONE_PERSON_DAYS.subn(rf"\g<1>{RM}\g<2>", s)
    if n:
        edit(f"number of days of one validation participant ({where})", n)
    return s


def walk(o, fn):
    if isinstance(o, str):
        return fn(o)
    if isinstance(o, list):
        return [walk(x, fn) for x in o]
    if isinstance(o, dict):
        return {k: walk(v, fn) for k, v in o.items()}
    return o


def public_transcript(raw):
    out = []
    for line in raw.decode("utf-8").splitlines():
        r = json.loads(line)
        for b in (r["content"] if r["kind"] == "assistant" else []):          # opaque API data: dropped, not marked
            if "signature" in b:
                del b["signature"]
                edit("signature of a reasoning block (opaque data of the API, not text)")
            if b.get("type") == "redacted_thinking" and b.get("data") != RM:
                b["data"] = RM
                edit("encrypted reasoning block")
        before = json.dumps(r, sort_keys=True)
        r = walk(r, lambda s: no_host(s, "folder path of the author's computer (session record)"))
        if r["kind"] == "tool_result":
            for rule in RESULT_RULES:
                r["result"] = rule(r["result"])
        elif r["kind"] == "assistant":
            for b in r["content"]:
                if b.get("type") == "thinking":
                    b["thinking"] = model_text(b["thinking"], "the model's reasoning")
                elif b.get("type") == "text":
                    b["text"] = model_text(b["text"], "the model's messages")
                elif b.get("type") == "tool_use":
                    b["input"] = walk(b["input"], lambda s: model_text(s, "the model's tool input"))
        if json.dumps(r, sort_keys=True) != before:
            r["public_copy"] = "edited: see README.md, 'What is not here, and what was removed'"
        out.append(json.dumps(r, ensure_ascii=False))
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------- the model's files
def public_tasks(text):
    """tasks.json: the clipping bounds of the continuous labels are their 0.5th and 99.5th percentiles; in the small
    cohorts these lie next to the lowest and highest values, so they are removed (train.py recomputes them)."""
    new, n = re.subn(r'("clip_(?:lo|hi)":\s*)-?[\d.]+(?:[eE][-+]?\d+)?', r"\g<1>null", text)
    need(n == 18, "tasks.json: expected the two clipping bounds of nine continuous labels")
    json.loads(new)
    edit("clipping bound of a continuous label (copies of tasks.json)", n)
    return new


def public_notebook(text):
    new, n = NOTEBOOK_RANGES.subn(NOTEBOOK_NEW, text)
    need(n == 1, "NOTEBOOK.md: the sentence with the observed channel ranges was not found exactly once")
    edit("sentence with the observed extremes of four channels (NOTEBOOK.md)")
    return new


def public_dictionary(text):
    before = EDITS.get("longest record of a split (data dictionary table, column 'max')", 0)
    new = rule_record_length(text)
    need(EDITS.get("longest record of a split (data dictionary table, column 'max')", 0) - before == 2,
         "DATA_DICTIONARY.md: expected two rows in the record-length table")
    return new


SKIP_DIRS = {".calls", ".nv", "cache", "tmp", "__pycache__"}
DROP_EXT = {".pt": "trained weights (*.pt)", ".npz": "per-participant scores (*.npz)", ".npy": "per-participant arrays (*.npy)",
            ".u8": "participant data", ".f32": "participant data", ".parquet": "participant tables", ".pyc": None}
KEEP_EXT = {".py", ".sh", ".json", ".txt", ".md"}


def copy_tree(src_rel, dst_rel, top=None, csv_ok=()):
    """Copy a folder written by the model: text files only; weights, arrays and tables stay behind."""
    base = os.path.join(SRC, src_rel)
    if top is not None:
        extra = sorted(set(os.listdir(base)) - set(top) - SKIP_DIRS)
        need(not extra, f"{src_rel}: unexpected entries {extra}")
    for dp, ds, fs in os.walk(base):
        for d in ds:
            if d in SKIP_DIRS and d != "__pycache__":
                LEFT_OUT[f"folder {d}/ of the model's work folder"] = LEFT_OUT.get(f"folder {d}/ of the model's work folder", 0) + 1
        ds[:] = sorted(d for d in ds if d not in SKIP_DIRS)
        for f in sorted(fs):
            rel = os.path.relpath(os.path.join(dp, f), base)
            ext = os.path.splitext(f)[1]
            if ext in DROP_EXT:
                if DROP_EXT[ext]:
                    LEFT_OUT[DROP_EXT[ext]] = LEFT_OUT.get(DROP_EXT[ext], 0) + 1
                continue
            need(ext in KEEP_EXT or rel in csv_ok, f"{src_rel}: unexpected file {rel}")
            data = read(os.path.join(src_rel, rel))
            text = data.decode("utf-8")
            new = no_host(text, "folder path of the author's computer (the model's log files)")
            if f == "tasks.json":
                new = public_tasks(new)
            if rel == "NOTEBOOK.md":
                new = public_notebook(new)
            write(os.path.join(dst_rel, rel), data if new == text else new)


def copy_file(src_rel, dst_rel=None, same=True):
    data = read(src_rel)
    text = data.decode("utf-8")
    new = no_host(text, "folder path of the author's computer (other files)")
    need(not same or new == text, f"{src_rel} holds a folder path of the author's computer")
    write(dst_rel or src_rel, data if new == text else new)
    return data


# ---------------------------------------------------------------------------------------------- helper modules
def segments(rel, names):
    """Exact source text of the named top-level definitions of a private module, in file order."""
    text = read(rel).decode("utf-8")
    out, found = [], set()
    for node in ast.parse(text).body:
        nm = None
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nm = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
        if nm in names:
            out.append(ast.get_source_segment(text, node))
            found.add(nm)
    need(found == set(names), f"{rel}: definitions not found: {sorted(set(names) - found)}")
    return "\n\n\n".join(out)


SCORING_HEAD = '''"""Scoring helpers of the test evaluation, gathered in one module for this repository.

In the author's working folder these definitions live in three other scripts
(score_llm.py: TAB, DOMAIN, DOMAINS, metric, skill; build_prompts.py: FEEL, WB_BANDS, TASKS; combine_test.py: LB,
METHODS, PAPER_NAME, load_published). Those scripts are not part of the paper and are not included.
Every definition below is the exact source text of the original, copied by tools/make_public_copy.py; only this
docstring, the import lines and the three comment lines were written for this file.
"""
import os, sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score

# ---- from score_llm.py: the benchmark's task table (domain and metric of each task, published metrics of the
#      benchmark's methods), the three metrics and the skill formula
'''
SCORING_TASKS = '''

# ---- from build_prompts.py: the 32 tasks as (output key, benchmark task, type, description, bands as (key, label,
#      benchmark code)); the output keys and the bands are not used here
'''
SCORING_PUBLISHED = '''

# ---- from combine_test.py: the per-person test predictions that the benchmark publishes for its eight methods
'''
KEY_HEAD = '''"""API-key reader used by nn_agent.py.

nn_agent.py is published byte for byte (its SHA-256 is in the session record), and it imports read_key from a module
of this name. In the author's working folder that module is a longer script that is not part of
the paper. Only the function below is reproduced here, in its exact source text (by tools/make_public_copy.py).
"""
import sys


'''
SCORER_DOC = '''"""Score a predictions table (anonymous participant id x 32 items) on the test or validation participants.

test:       skill against the published predictions of the benchmark's linear reference with the benchmark's formula,
            every published method alongside, 95% intervals from one shared participant bootstrap (1,000 resamples,
            seed 42), and the difference from each published method. A participant without a prediction gets the
            published prediction of the linear reference. Aggregates only.
validation: per-item metric on the validation cohorts and skill against the re-implemented linear reference (the
            metrics in the task sheet), point estimates.

The test run of the paper:
    python -I src/score_predictions.py BUNDLE_ROOT data/derived/nn_session/run1/test/pred_test.csv test --name fable_nn

Needs private files that are not in this repository (README.md, "Private inputs"): the map from the anonymous
participant ids to the OpenMHC user ids (INDEX below), the benchmark's leaderboard predictions and, for validation,
the label lookup. This is the author's script; for this repository its docstring was rewritten and its three import
lines of helper modules were replaced by one import from src/mhc_scoring.py. Nothing below the imports was changed.
"""'''


def swap(text, old, new, what):
    need(text.count(old) == 1, f"{what}: the text to replace was not found exactly once")
    return text.replace(old, new)


# ============================================================================================== build
t0 = time.time()
se = json.loads(read(f"{NS}/run1/session.json"))
fz = json.loads(read(f"{NS}/run1/FREEZE.json"))

# start from an empty copy: everything in these five folders is written by this script
need(SRC != DST and not SRC.startswith(DST + os.sep) and not DST.startswith(SRC + os.sep)
     and os.path.isfile(os.path.join(SRC, NS, "run1", "transcript.jsonl")),
     "give the private working folder as the argument; it must lie outside this repository")
for d in ("src", "prompts", "results", "data", "paper"):
    shutil.rmtree(os.path.join(DST, d), ignore_errors=True)

# ---- 1. harness, brief, tools (as run)
need(sha(copy_file("src/nn_agent.py")) == se["runner_sha256"], "src/nn_agent.py is not the harness that ran the session")
need(sha(copy_file("prompts/nn_system_v1.md")) == se["system_prompt_sha256"], "the brief differs from the one that was used")
need(sha(copy_file("results/nn_env_requirements.lock.txt")) == se["environment"]["nn_env_lock_sha256"],
     "the package list of the sandbox differs from the recorded one")
for f in ("src/nn_info.py", "src/openmhc_data.py", "src/nn_test_predict.py",
          "src/linear_baseline.py", "src/linear_reference_validation.py", "src/minute_features.py", "src/nn_sandbox_files/score.py", "results/fable_nn_test_skill.csv", "results/fable_nn_test_per_task.csv",
          "results/openmhc_paper_table27.csv", "results/nn_raw_build.log"):
    copy_file(f)
s = read("src/build_nn_raw.py").decode("utf-8")
s, n = re.subn(r"(?s)Participant ids are the anonymous ids [^()]*\([^()]*\)\.\n",
               "Participant ids are the anonymous ids of the study (tr" + "0" * 5 + "... for training, va... for validation, "
               "te... for\ntest).\n", s)
need(n == 1, "src/build_nn_raw.py: the comment on the participant ids was not found exactly once")
need(no_host(s, "x") == s, "src/build_nn_raw.py holds a folder path of the author's computer")
write("src/build_nn_raw.py", s)
s = read("src/nn_session.sh").decode("utf-8")
s, n = re.subn(r"(?m)^KEY=.*$", 'KEY="${NN_KEY_FILE:?set NN_KEY_FILE to the file that holds the Anthropic API key}"', s)
need(n == 1, "src/nn_session.sh: the line that names the key file was not found exactly once")
write("src/nn_session.sh", no_host(s, "folder path of the author's computer (other files)"))
os.chmod(os.path.join(DST, "src/nn_session.sh"), 0o755)

write("src/mhc_scoring.py", SCORING_HEAD + segments("src/score_llm.py", ["TAB", "DOMAIN", "DOMAINS", "metric", "skill"])
      + SCORING_TASKS + segments("src/build_prompts.py", ["FEEL", "WB_BANDS", "TASKS"])
      + SCORING_PUBLISHED + segments("src/combine_test.py", ["LB", "METHODS", "PAPER_NAME", "load_published"]) + "\n")
write("src/run_claude.py", KEY_HEAD + segments("src/run_claude.py", ["read_key"]) + "\n")
s = read("src/score_predictions.py").decode("utf-8")
a, b = s.index('"""'), s.index('"""', s.index('"""') + 3) + 3
s = s[:a] + SCORER_DOC + s[b:]
s = swap(s, "from score_llm import metric, skill, DOMAIN\nfrom build_prompts import TASKS\nfrom combine_test import load_published, METHODS\n",
         "from mhc_scoring import metric, skill, DOMAIN, TASKS, load_published, METHODS\n", "src/score_predictions.py")
write("src/score_predictions.py", s)

# ---- 2. what the model was given
R, W, INFO = f"{NS}/run1", f"{NS}/work", f"{NS}/info"
need(sha(copy_file(f"{INFO}/manifest.json")) == se["data_manifest_sha256"], "info/manifest.json differs from the recorded one")
copy_file(f"{INFO}/task_sheet.csv")
need(read(f"{INFO}/score.py") == read("src/nn_sandbox_files/score.py"), "the two copies of score.py differ")
copy_file(f"{INFO}/score.py")
write(f"{INFO}/DATA_DICTIONARY.md", public_dictionary(read(f"{INFO}/DATA_DICTIONARY.md").decode("utf-8")))

# ---- 3. the session record
need(sha(copy_file(f"{R}/system_prompt.md")) == se["system_prompt_sha256"], "the stored brief differs from its recorded hash")
for f in ("tools.json", "session.json", "state.json", "progress.log", "FREEZE.json", "final_message.md", "test/run.json",
          "test/log.txt"):
    copy_file(f"{R}/{f}")
for i in range(1, 100):
    if not os.path.exists(os.path.join(SRC, R, f"acceptance_{i:02d}.json")):
        break
    copy_file(f"{R}/acceptance_{i:02d}.json")
    copy_file(f"{R}/acceptance_{i:02d}/log.txt")
    LEFT_OUT["per-participant validation predictions of an acceptance check"] = i
LEFT_OUT["per-participant test predictions (pred_test.csv)"] = 1
LEFT_OUT["raw API message list (same content as the transcript)"] = 1
write(f"{R}/transcript.jsonl", public_transcript(read(f"{R}/transcript.jsonl")))
copy_tree(f"{R}/frozen_final", f"{R}/frozen_final")

# ---- 4. everything the model wrote in its work folder
copy_tree(W, W, top=("NOTEBOOK.md", "runs.csv", "src", "notes", "jobs", "runs", "final"), csv_ok=("runs.csv",))

# ---- 5. the paper: sources, generated numbers and tables, charts, analysis scripts
P = "paper"
for f in ["Makefile", "main.tex", "supplement.tex", "preamble.tex", "refs.bib", "main.pdf", "supplement.pdf"]:
    write(f"{P}/{f}", read(f"{P}/{f}"))
for sub, exts in (("sections", (".tex",)), ("generated", (".tex", ".txt", ".json")), ("figures", (".pdf", ".png")),
                  ("analysis", (".py",))):
    for f in sorted(os.listdir(os.path.join(SRC, P, sub))):
        if os.path.isdir(os.path.join(SRC, P, sub, f)):
            continue
        need(f.endswith(exts), f"paper/{sub}: unexpected file {f}")
        data = read(f"{P}/{sub}/{f}")
        if f == "make_numbers.py":
            data = swap(data.decode("utf-8"), "from score_llm import metric, skill, DOMAIN, DOMAINS, TAB\nfrom combine_test import load_published, METHODS, PAPER_NAME\n",
                        "from mhc_scoring import metric, skill, DOMAIN, DOMAINS, TAB, load_published, METHODS, PAPER_NAME\n",
                        "paper/analysis/make_numbers.py")
        if not f.endswith((".pdf", ".png")):
            text = data if isinstance(data, str) else data.decode("utf-8")
            need(no_host(text, "x") == text, f"paper/{sub}/{f} holds a folder path of the author's computer")
        write(f"{P}/{sub}/{f}", data)

# counts of cases below ten are not written out (paper/analysis/make_numbers.py leaves them empty)
for f in ("numbers.json", "part_test.json"):
    need(not re.search(r'"positives":\s*[1-9]\s*[,}\n]', open(os.path.join(DST, P, "generated", f), encoding="utf-8").read()),
         f"paper/generated/{f} holds a count of cases below ten")

# ============================================================================================== checks
expect = {"longest record of a split (data dictionary table, column 'max')": 4,          # transcript 2 + dictionary 2
          "largest value of a channel in a sample of days (table column 'max')": 19,
          "lowest or highest heart rate in a sample of days": 2,
          "lowest or highest value of a continuous label": 18,
          "lowest number of labels of a participant": 1,
          "highest value of a continuous label (second occurrence)": 1,
          "99.9th percentile of flights climbed in a sample of days (fewer than ten participants reach it)": 1,
          "number of days of one validation participant": 3,
          "number of days of one validation participant (the model's reasoning)": 1,
          "sentence with the observed extremes of four channels (the model's tool input)": 1,
          "sentence with the observed extremes of four channels (NOTEBOOK.md)": 1}
for k, v in expect.items():
    need(EDITS.get(k, 0) == v, f"'{k}': {EDITS.get(k, 0)} places edited, {v} expected; the record has changed, read it again")
# a second pass over the public transcript must find nothing left to remove
snapshot = dict(EDITS)
again = public_transcript(open(os.path.join(DST, R, "transcript.jsonl"), "rb").read())
need(EDITS == snapshot, "a second pass over the public transcript still found something to remove")
EDITS.clear(); EDITS.update(snapshot)
# files that are published unchanged: compare with the hashes recorded when the model was frozen
same = [k for k, v in fz["files_sha256"].items()
        if os.path.exists(os.path.join(DST, R, "frozen_final", k)) and sha(open(os.path.join(DST, R, "frozen_final", k), "rb").read()) == v]
absent = [k for k in fz["files_sha256"] if not os.path.exists(os.path.join(DST, R, "frozen_final", k))]
changed = sorted(set(fz["files_sha256"]) - set(same) - set(absent))
need(all(k.endswith(".pt") for k in absent), f"frozen deliverable: files other than weights are missing: {absent[:5]}")
need(changed == ["tasks.json"], f"frozen deliverable: unexpected differences from the frozen hashes: {changed}")

# What the scripts of paper/analysis read from the author's folder and cannot find here: finish times of the runs
# (file times of results that are not published), the length of the unedited tool results, and the hashes, file
# times and Python version that Supplementary Table S2 lists. Times are seconds since the epoch or local times
# (UTC+01:00), with the same rules as make_numbers.py and si.py.
fin = {}
for run in sorted(os.listdir(os.path.join(SRC, W, "runs"))):
    d = os.path.join(SRC, W, "runs", run)
    f = next((p for p in (f"{d}/cv.json", f"{d}/oof.npz", f"{d}/enc.pt", f"{d}/log.txt") if os.path.exists(p)), None)
    if f is not None:
        fin[run] = os.path.getmtime(f)
recs = [json.loads(l) for l in read(f"{R}/transcript.jsonl").decode("utf-8").splitlines()]
evs = {}
for f in ("src/nn_test_predict.py", "src/score_predictions.py", "src/score_llm.py", "src/combine_test.py"):
    evs[f] = {"sha256": sha(read(f)),
              "last_changed": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(os.path.getmtime(os.path.join(SRC, f)) + 3600))}
pyv = re.search(r"^version\s*=\s*(\S+)", read(".venv-nn/pyvenv.cfg").decode("utf-8"), flags=re.M).group(1)

rep = {"built": time.strftime("%Y-%m-%d"), "files_written": len(WRITTEN), "edits": dict(sorted(EDITS.items())),
       "left_out": dict(sorted(LEFT_OUT.items())),
       "frozen_deliverable": {"files_in_FREEZE.json": len(fz["files_sha256"]), "published_unchanged": len(same),
                              "weights_not_published": len(absent), "published_with_edits": changed},
       "hashes_checked": ["src/nn_agent.py = session.json runner_sha256",
                          "prompts/nn_system_v1.md = run1/system_prompt.md = session.json system_prompt_sha256",
                          "info/manifest.json = session.json data_manifest_sha256",
                          "results/nn_env_requirements.lock.txt = session.json environment.nn_env_lock_sha256"],
       "run_finish_times": fin,
       "result_chars_original": sum(len(r["result"]) for r in recs if r["kind"] == "tool_result"),
       "evaluation_scripts": evs,
       "sandbox_python": pyv}
with open(os.path.join(DST, "PUBLIC_COPY.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
    f.write("\n")
# list of every file with its SHA-256 (check with: sha256sum -c MANIFEST.sha256)
lines = []
for dp, ds, fs in os.walk(DST):
    ds[:] = sorted(d for d in ds if d != ".git")
    for f in sorted(fs):
        rel = os.path.relpath(os.path.join(dp, f), DST)
        if rel != "MANIFEST.sha256":
            lines.append((rel, sha(open(os.path.join(DST, rel), "rb").read())))
with open(os.path.join(DST, "MANIFEST.sha256"), "w", encoding="utf-8") as f:
    f.write("".join(f"{h}  {rel}\n" for rel, h in sorted(lines)))
print(f"public copy written: {len(WRITTEN)} files in {time.time() - t0:.0f} s; MANIFEST.sha256 lists {len(lines)} files")
for k, v in rep["edits"].items():
    print(f"  edited  {v:>4}  {k}")
for k, v in rep["left_out"].items():
    print(f"  left out {v:>4}  {k}")
print(f"  frozen deliverable: {len(same)} files unchanged, {len(absent)} weight files not published, edited: {changed}")
