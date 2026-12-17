#!/usr/bin/env python3
"""Documents of the Supplementary Information, copied from the session record into paper/generated/.

Run from the project root (the folder that holds paper/, src/ and data/):   python -I paper/analysis/si.py

Verbatim copies (plain text, included with listings):
  si_dictionary.txt     the data dictionary the model was given
  si_notebook.txt       the model's lab notebook at the end of the session
  si_final_message.txt  the model's final message
  si_readme.txt         the README of the delivered model
Generated LaTeX:
  si_tools.tex          the seven tools: name, description, parameters (from tools.json)
  si_session.tex        configuration, limits, prices and hashes of the session (from session.json and FREEZE.json),
                        with the hashes and last-change times of the evaluation scripts and the sandbox's package versions
  table_config.tex      every setting of the delivered model (from the run configurations and the delivered code)
  table_channels.tex    the 19 channels (from the data dictionary)

Two kinds of change are made to the verbatim copies and are listed in the printed report:
  1. three non-ASCII characters are written in ASCII (typography only);
  2. single-participant extreme values are removed (the data-use terms do not allow publishing any portion of the
     data): the maxima of record length in the data dictionary and the observed channel ranges in the notebook.
Nothing else is altered. No participant data are read by this script.
"""
import hashlib, json, os, re, time

RUN = "data/derived/nn_session/run1"
WORK = "data/derived/nn_session/work"
INFO = "data/derived/nn_session/info"
G = "paper/generated"
ASCII = {"\u00a7": "section ", "\u00b1": "+-", "\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2192": "->", "\u00d7": "x",
         "\u2265": ">=", "\u2264": "<=", "\u2026": "...", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
report = []


def to_ascii(t, name):
    n = 0
    for a, b in ASCII.items():
        n += t.count(a); t = t.replace(a, b)
    bad = sorted({c for c in t if ord(c) > 126})
    assert not bad, (name, bad)
    if n:
        report.append(f"{name}: {n} non-ASCII character(s) written in ASCII")
    return t


def tex(s):
    """Escape plain text for LaTeX."""
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"),
                 ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}"), ("<", "\\textless{}"), (">", "\\textgreater{}")):
        if a == "\\":
            s = s.replace(a, "\x00")
        elif a in "{}":
            s = s.replace(a, "\x01" + a)
        else:
            s = s.replace(a, b)
    return s.replace("\x01{", "\\{").replace("\x01}", "\\}").replace("\x00", "\\textbackslash{}")


# ---------------------------------------------------------------- brief (not copied here; its hash goes into si_session.tex)
se = json.load(open(f"{RUN}/session.json"))
raw = open(f"{RUN}/system_prompt.md", "rb").read()
h = hashlib.sha256(raw).hexdigest()
assert h == se["system_prompt_sha256"], "the stored brief differs from the hash recorded at the start of the session"
report.append(f"brief: {len(raw):,} bytes, SHA-256 {h[:16]}... equals the hash recorded at session start")

# ---------------------------------------------------------------- data dictionary (two maxima removed)
t = open(f"{INFO}/DATA_DICTIONARY.md", encoding="utf-8").read()
rows = [l for l in t.splitlines() if re.match(r"\| (train|validation) \|", l)]
assert len(rows) == 2
for l in rows:
    c = l.split("|")
    # columns: '', split, participants, with sensor days, days, array GB, median, 10th, 90th, max, exactly 1 day, 7 days or fewer, ''
    assert len(c) == 13, len(c)
    c[9] = " [removed] "
    t = t.replace(l, "|".join(c))
report.append("data dictionary: the 'max' column of the record-length table (2 cells) removed")
open(f"{G}/si_dictionary.txt", "w").write(to_ascii(t, "data dictionary"))

# channel table
ch = [l for l in open(f"{INFO}/DATA_DICTIONARY.md", encoding="utf-8").read().splitlines() if re.match(r"\| \d+ \|", l)]
assert len(ch) == 19
L = ["\\begin{tabular}{@{}rllrr@{}}", "\\toprule", "Index & Channel & Stored unit and meaning & Missing (\\%) & Non-zero (\\%) \\\\", "\\midrule"]
short = {5: "beats per second; Apple Watch heart rate", 6: "small calories per minute; Apple Watch active energy burned",
         7: "0/1; asleep in that minute (HealthKit sleep analysis)", 8: "0/1; in bed in that minute (HealthKit sleep analysis)"}
for l in ch:
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    i = int(c[0]); unit = c[2].lower(); mean = c[3]
    desc = short.get(i, f"{unit}; {mean}")
    L.append(f"{i} & \\texttt{{{tex(c[1])}}} & {tex(desc)} & {c[4].rstrip('%')} & {c[5].rstrip('%')} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_channels.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- notebook (observed channel ranges removed)
t = open(f"{WORK}/NOTEBOOK.md", encoding="utf-8").read()
# The sentence is found by its wording only, so that this script does not itself contain the removed values.
m = re.search(r"steps up to ~[\d,]+/min,\s+distance up to ~[\d,]+ m/min, HR [\d.]+-[\d.]+ beats/s \([\d]+-[\d]+ bpm\), "
              r"energy up to ~[\d,]+ cal/min\.", t)
gone = "[observed ranges of steps, distance, heart rate and energy removed from this copy]."
if m:
    t = t.replace(m.group(0), gone)
    report.append("notebook: one sentence with the observed extreme values of four channels removed")
else:                      # the public copy of the notebook: the sentence is already removed
    assert gone in t, "the sentence with the observed channel ranges was not found in the notebook"
    report.append("notebook: the sentence with the observed extreme values of four channels is already removed in this copy")
open(f"{G}/si_notebook.txt", "w").write(to_ascii(t, "notebook"))

# ---------------------------------------------------------------- final message and README (unchanged)
for src, dst, name in ((f"{RUN}/final_message.md", "si_final_message.txt", "final message"),
                       (f"{RUN}/frozen_final/README.md", "si_readme.txt", "README")):
    open(f"{G}/{dst}", "w").write(to_ascii(open(src, encoding="utf-8").read(), name))

# ---------------------------------------------------------------- tools
tools = json.load(open(f"{RUN}/tools.json"))
assert hashlib.sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest() == se["tools_sha256"], \
    "the stored tool definitions differ from the hash recorded at the start of the session"
L = ["\\begin{description}[leftmargin=1.2em, style=nextline, itemsep=4pt]"]
for tl in tools:
    props = tl["input_schema"].get("properties", {}); req = set(tl["input_schema"].get("required", []))
    L.append(f"\\item[\\texttt{{{tex(tl['name'])}}}] {tex(' '.join(tl['description'].split()))}")
    if props:
        L.append("\\par\\smallskip\\noindent\\emph{Parameters:} " + " ".join(
            f"\\texttt{{{tex(k)}}} ({tex(v.get('type', ''))}{', required' if k in req else ''}): {tex(' '.join(v.get('description', '').split()))}"
            for k, v in props.items()))
    else:
        L.append("\\par\\smallskip\\noindent\\emph{Parameters:} none.")
L.append("\\end{description}")
open(f"{G}/si_tools.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- session configuration and hashes
fz = json.load(open(f"{RUN}/FREEZE.json")); tr = json.load(open(f"{RUN}/test/run.json"))


def when(t):
    """A time written by the harness (local time of the author's computer, UTC+01:00) in one format."""
    t = t.replace("T", " ")
    if re.search(r"[+-]\d{4}$", t):
        assert t.endswith("+0100"), t
        t = t[:-5]
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", t), t
    return t + " (UTC+01:00)"


def hx(h):
    """A full SHA-256 hash on two lines of 32 characters (one line does not fit the column)."""
    assert re.fullmatch(r"[0-9a-f]{64}", h), h
    return f"\\texttt{{{h[:32]}}}\\newline\\texttt{{{h[32:]}}}"


# the scripts that froze, ran and scored the model on the test set: hash and time of the last change (file time)
EVAL = ["src/nn_test_predict.py", "src/score_predictions.py", "src/score_llm.py", "src/combine_test.py"]
PC = json.load(open("PUBLIC_COPY.json")) if os.path.exists("PUBLIC_COPY.json") else {}


def eval_script(f):
    """SHA-256 and last change (file time, UTC+01:00) of an evaluation script as it is in the author's folder."""
    if PC:   # public copy: recorded from the author's folder by tools/make_public_copy.py (two of these are not here)
        return PC["evaluation_scripts"][f]["sha256"], PC["evaluation_scripts"][f]["last_changed"]
    return (hashlib.sha256(open(f, "rb").read()).hexdigest(),
            time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(os.path.getmtime(f) + 3600)))


ev = []
for f in EVAL:
    h_, t = eval_script(f)
    assert t < se["started"], f"{f} was changed after the session started"
    ev.append((f"Evaluation script \\texttt{{{tex(f)}}}", f"{hx(h_)}\\newline last changed {t} (UTC+01:00)"))
# the software inside the sandbox
lockf = "results/nn_env_requirements.lock.txt"
assert hashlib.sha256(open(lockf, "rb").read()).hexdigest() == se["environment"]["nn_env_lock_sha256"]
lock = dict(l.strip().split("==", 1) for l in open(lockf) if "==" in l)
pyver = PC["sandbox_python"] if PC else re.search(r"^version\s*=\s*(\S+)", open(".venv-nn/pyvenv.cfg").read(), flags=re.M).group(1)
sw = (f"Python {pyver}; PyTorch {lock['torch']} (CUDA runtime {lock['nvidia-cuda-runtime']}); NumPy {lock['numpy']}; "
      f"pandas {lock['pandas']}; pyarrow {lock['pyarrow']}; SciPy {lock['scipy']}; scikit-learn {lock['scikit-learn']}")
pr = se["prices_usd_per_mtok"]; lim = se["limits"]; env = se["environment"]
rowsS = [("Model identifier", f"\\texttt{{{se['model']}}}"), ("Effort level", se["effort"]),
         ("Output tokens per turn (maximum)", f"{se['max_tokens']:,}"),
         ("Thinking", f"{se['thinking']['type']}, shown as {se['thinking']['display']}"), ("Prompt cache lifetime", se["cache_ttl"]),
         ("List prices (US\\$ per million tokens)", f"input {pr['in']:g}; output {pr['out']:g}; cache write (1 h) {pr['w1h']:g}; cache read {pr['read']:g}"),
         ("Limits enforced by the harness", f"US\\${lim['max_usd']:g} of model usage (no turn is started within US\\$0.75 of it); "
                                            f"{lim['gpu_hours']:g} GPU-hours; {lim['job_hours']:g} h per job; "
                                            f"{lim['work_gb']:g} GB of work files (checked before each file write and job start); "
                                            f"{lim['memory'].replace('G', ' GB')} of memory"),
         ("Context restart threshold", f"{lim['handover_tokens']:,} tokens (not reached)"),
         ("Graphics card and driver", tex(env["nvidia_smi"])), ("Operating system kernel", tex(env["kernel"])),
         ("Vendor software kit", f"anthropic {tex(env['anthropic_sdk'])} (Python)"),
         ("Software in the sandbox", sw),
         ("Session start", when(se["started"])), ("Deliverable frozen", when(fz["frozen"])), ("Test run", when(tr["time"])),
         ("SHA-256 of the brief", hx(se["system_prompt_sha256"])),
         ("SHA-256 of the tool definitions", hx(se["tools_sha256"])),
         ("SHA-256 of the harness", hx(se["runner_sha256"])),
         ("SHA-256 of the data manifest", hx(se["data_manifest_sha256"])),
         ("SHA-256 of the software environment lock file", hx(env["nn_env_lock_sha256"])),
         ("SHA-256 of the test predictions", hx(tr["pred_sha256"]))] + ev
L = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.36\\textwidth}>{\\raggedright\\arraybackslash}p{0.6\\textwidth}@{}}",
     "\\toprule", "Item & Value \\\\", "\\midrule"]
L += [f"{a} & {b} \\\\" for a, b in rowsS]
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/si_session.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- every setting of the delivered model
N = json.load(open(f"{G}/numbers.json")); F = N["session"]["final"]
ce = F["config"][F["enc_runs"][0]]; cf = F["config"][F["ft_runs"][0]]
for r in F["enc_runs"]:
    c = json.load(open(f"{WORK}/runs/{r}/config.json"))
    assert {k: v for k, v in c.items() if k not in ("seed", "run")} == {k: v for k, v in ce.items() if k not in ("seed", "run")}, r
for r in F["ft_runs"]:
    c = json.load(open(f"{WORK}/runs/{r}/config.json"))
    assert {k: v for k, v in c.items() if k not in ("seed", "run", "init")} == {k: v for k, v in cf.items() if k not in ("seed", "run", "init")}, r
FF = f"{RUN}/frozen_final"
pre_src = open(f"{FF}/src/pretrain_con2.py").read(); ft_src = open(f"{FF}/src/train_sup3.py").read()
proj = re.search(r"nn\.Linear\(enc\.demb, (\d+)\), nn\.GELU\(\), nn\.Linear\(\d+, (\d+)\)", pre_src).groups()
warm_pre = re.search(r"OneCycleLR\(.*?pct_start=([0-9.]+), anneal_strategy=\"cos\"", pre_src).group(1)
warm_ft = re.search(r"OneCycleLR\(.*?pct_start=([0-9.]+), anneal_strategy=\"cos\"", ft_src).group(1)
assert "torch.optim.AdamW" in pre_src and "torch.optim.AdamW" in ft_src and "torch.float16" in pre_src and "torch.float16" in ft_src
assert re.search(r"nS = args\.B // 4", pre_src) and re.search(r"m = min\(args\.m, n // 2\)", pre_src)
fold_seed = re.search(r"seed (\d+), stratified by number of days", open(f"{FF}/train.py").read()).group(1)
mj = json.load(open(f"{FF}/models.json"))
assert len({m_["weight"] for m_ in mj["models"]}) == 1
demb = re.search(r"demb=(\d+)", open(f"{FF}/src/model.py").read()).group(1)
seq = lambda xs: ", ".join(str(x) for x in xs)
pct = lambda x: f"{100 * float(x):g}\\%"
rowsC = [("Label-free pre-training", None),
         ("Runs and seeds", f"{len(F['enc_runs'])} encoders, seeds {seq(F['enc_seeds'])}; all training participants"),
         ("Objective", f"InfoNCE between two sets of days of a participant, temperature {ce['temp']:g}; projection "
                       f"{demb} $\\rightarrow$ {proj[0]} $\\rightarrow$ {proj[1]}"),
         ("Batch", f"{ce['B']} participants with at least two days, two disjoint sets of up to {ce['m']} days each "
                   f"(one day each with two or three days); {ce['B'] // 4} single-day participants as further negatives"),
         ("Optimisation", f"{ce['steps']:,} steps; AdamW, learning rate {ce['lr']:g}, weight decay {ce['wd']:g}; one-cycle "
                          f"schedule with cosine annealing, warm-up {pct(warm_pre)} of the steps; float16 mixed precision"),
         ("Supervised fine-tuning", None),
         ("Runs and seeds", f"one run per encoder, seeds {seq(F['ft_seeds'])}; each run trains {len(cf['folds'].split(','))} "
                            f"networks, one per held-out participant fold"),
         ("Folds", f"{len(cf['folds'].split(','))} folds of the training participants, stratified by number of days (seed {fold_seed})"),
         ("Batch", f"{cf['B']} participants, up to {cf['K']} random days each; prediction uses all days"),
         ("Optimisation", f"{cf['epochs']} epochs; AdamW, learning rate {cf['lr']:g} (encoder $\\times$ {cf['enc_lr_mult']:g}), "
                          f"weight decay {cf['wd']:g} on weight matrices only; one-cycle schedule with cosine annealing, "
                          f"warm-up {pct(warm_ft)}; float16 mixed precision"),
         ("Head", f"mean and standard deviation of the day embeddings, log number of days, single-day flag; hidden width "
                  f"{cf['dh']}, dropout {cf['drop']:g}"),
         ("Weight averaging", f"exponential moving average of the weights, decay rising to {cf['ema']:g} over the first steps; "
                              "the averaged weights are saved and used for prediction"),
         ("Losses", "binary cross-entropy (binary tasks); cross-entropy over the stored codes (banded tasks); squared error "
                    "on standardised targets clipped at the 0.5th and 99.5th percentiles of the training participants "
                    "(continuous tasks)"),
         ("Task weights", "one over the number of tasks in the domain, times the share of the batch that has the label"),
         ("Ensemble", None),
         ("Networks", f"{len(mj['models'])}; the scores of each network are standardised with the mean and standard deviation "
                      f"of its run's out-of-fold scores and averaged with equal weights")]
L = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.2\\textwidth}>{\\raggedright\\arraybackslash}p{0.76\\textwidth}@{}}",
     "\\toprule", "Setting & Value \\\\", "\\midrule"]
for a, b in rowsC:
    L.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\emph{{{a}}}}} \\\\" if b is None else f"\\quad {a} & {b} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_config.tex", "w").write("\n".join(L) + "\n")
report.append(f"configuration table: {sum(b is not None for _, b in rowsC)} settings")
open(f"{G}/si_report.txt", "w").write("\n".join(report) + "\n")
print("\n".join(report))
