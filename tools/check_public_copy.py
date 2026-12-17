#!/usr/bin/env python3
"""Independent check of this repository: no participant-level data, no secret and no private path may be in it.

Usage (from the repository root):
    python -I tools/check_public_copy.py                              checks that need nothing else
    python -I tools/check_public_copy.py /path/to/private/apple_llm   also compares with the private folder: looks for
                                                                      every OpenMHC user id and anonymous id, and
                                                                      confirms that the session record differs from
                                                                      the private one only at the removed places
Prints counts and file names only. Exit code 0 = every check passed.
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIV = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
NS = "data/derived/nn_session"
RM = "[removed]"
fails = []


def check(ok, msg):
    print(("ok    " if ok else "FAIL  ") + msg)
    if not ok:
        fails.append(msg)


files = []
for dp, ds, fs in os.walk(ROOT):
    ds[:] = [d for d in ds if d != ".git"]
    for f in fs:
        files.append(os.path.relpath(os.path.join(dp, f), ROOT))
files.sort()

# ---------------------------------------------------------------------------------------------- 1. kinds of files
TEXT_EXT = {".py", ".sh", ".json", ".jsonl", ".txt", ".md", ".csv", ".tex", ".bib", ".log", ".cff"}
BIN_EXT = {".pdf", ".png"}
NAMES = {"Makefile", "LICENSE", ".gitignore", "MANIFEST.sha256"}
CSV_OK = {"results/fable_nn_test_skill.csv", "results/fable_nn_test_per_task.csv", "results/openmhc_paper_table27.csv",
          f"{NS}/info/task_sheet.csv", f"{NS}/work/runs.csv"}
odd = [f for f in files if os.path.splitext(f)[1] not in TEXT_EXT | BIN_EXT and os.path.basename(f) not in NAMES]
check(not odd, f"only text, PDF and PNG files ({len(files)} files){': unexpected ' + str(odd[:5]) if odd else ''}")
csv = [f for f in files if f.endswith(".csv") and f not in CSV_OK]
check(not csv, f"no table other than the five aggregate ones{': ' + str(csv[:5]) if csv else ''}")
binary = [f for f in files if os.path.splitext(f)[1] in BIN_EXT and not f.startswith("paper/")]
check(not binary, "PDF and PNG files only in paper/")
big = [f for f in files if os.path.getsize(os.path.join(ROOT, f)) > 2 * 2 ** 20]
check(not big, f"no file above 2 MB{': ' + str(big[:5]) if big else ''}")

def strings(o, out, skip=()):
    """Every string of a decoded JSON value (keys too), in order."""
    if isinstance(o, str):
        out.append(o)
    elif isinstance(o, list):
        [strings(x, out, skip) for x in o]
    elif isinstance(o, dict):
        for k, v in sorted(o.items()):
            if k not in skip:
                out.append(k)
                strings(v, out, skip)
    return out


texts, TRANSCRIPT = {}, f"{NS}/run1/transcript.jsonl"
for f in files:
    if os.path.splitext(f)[1] in BIN_EXT:
        continue
    try:
        texts[f] = open(os.path.join(ROOT, f), encoding="utf-8").read()
    except UnicodeDecodeError:
        check(False, f"{f} is not UTF-8 text")
# The transcript holds one JSON record per line. Every search below runs on its decoded text (what a reader sees),
# and the raw file is searched as well where a pattern cannot be confused by JSON escapes.
tr = [json.loads(l) for l in texts[TRANSCRIPT].splitlines()]
raw_transcript = texts[TRANSCRIPT]
texts[TRANSCRIPT] = "\n".join(x for r in tr for x in strings(r, []))


def hits(pattern, skip=()):
    rx = re.compile(pattern)
    return {f: len(rx.findall(t)) for f, t in texts.items() if f not in skip and rx.search(t)}


# ---------------------------------------------------------------------------------------------- 2. secrets and paths
SECRETS = {"Anthropic API key": r"sk-ant-[A-Za-z0-9_-]{12,}", "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})",
           "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "AWS key id": r"\bAKIA[0-9A-Z]{16}\b",
           "Slack token": r"\bxox[baprs]-[A-Za-z0-9-]{10,}", "bearer token": r"(?i)authorization:\s*bearer\s+[A-Za-z0-9._-]{20,}"}
for name, pat in SECRETS.items():
    h = hits(pat)
    check(not h, f"no {name}{': ' + str(sorted(h)[:5]) if h else ''}")
# (written with one-character classes so that these lines do not match themselves)
h = hits(r"(?:/run/medi[a]/|/hom[e]/[A-Za-z0-9_.-]+/|/User[s]/[A-Za-z0-9_.-]+/|[A-Za-z]:\\User[s]\\)")
for name, pat in SECRETS.items():
    check(not re.search(pat, raw_transcript), f"no {name} in the raw transcript file")
check(not h, f"no absolute path of a personal computer{': ' + str(sorted(h)[:5]) if h else ''}")
h = hits(r"Download[s]/|[-_]ke[y]\.txt")
check(not h, f"no name of a key file{': ' + str(sorted(h)[:5]) if h else ''}")
mail = hits(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9_(.\[])")
mail_ok = {"paper/main.tex"}                     # the author's contact address in the manuscript
check(set(mail) <= mail_ok, f"e-mail addresses only in the manuscript's author block (files: {sorted(mail)})")

# ---------------------------------------------------------------------------------------------- 3. participant ids
se = json.loads(texts[f"{NS}/run1/session.json"])
ids = "(?<![A-Za-z0-9])(?:" + "|".join(se["id_mask_shapes"]) + ")(?![A-Za-z0-9])"
h = hits(ids)
EXAMPLE = "tr" + "0" * 5                    # the format example in the docstring of build_nn_raw.py
check(h == {"src/build_nn_raw.py": 1} and EXAMPLE in texts["src/build_nn_raw.py"],
      f"no anonymous participant id (one format example in the docstring of build_nn_raw.py is allowed); found in {h}")

# ---------------------------------------------------------------------------------------------- 4. the session record
res = [r for r in tr if r["kind"] == "tool_result"]
check(not any("signature" in b for r in tr if r["kind"] == "assistant" for b in r["content"]), "no signature of a reasoning block")
LIST = r"\[((?:\[removed\]|[^\]])*)\]"
bad = n_ok = 0
for r in res:
    t = r["result"]
    for l in t.split("\n"):
        if re.match(r"\| (train|validation) \|", l):
            ok = l.split("|")[9].strip() == RM; bad += not ok; n_ok += ok
    hdr = None
    for l in t.split("\n"):
        if re.search(r"^\s*ch\s+nan\s+dayAllNaN\b.*\bmax\s*$", l):
            hdr = len(l.split()); continue
        if hdr and len(l.split()) == hdr + 1 and l.split()[0].isdigit():
            ok = l.split()[-1] == RM; bad += not ok; n_ok += ok
            if l.split()[1] == "iphone_flights":          # its 99.9th percentile: fewer than ten participants reach it
                ok = l.split()[-2] == RM; bad += not ok; n_ok += ok
        elif hdr:
            hdr = None
    for pat, sep, first, last in ((r"hr quantiles bpm " + LIST, None, 1, 1), (r"\bq=" + LIST, ",", 1, 1),
                                  (r"label-count per person quantiles " + LIST, ",", 1, 0),
                                  (r"vigorous_act: share zero \S+ quantiles " + LIST, None, 0, 1)):
        for m in re.finditer(pat, t):
            p = [x.strip() for x in (m.group(1).split(sep) if sep else m.group(1).split())]
            for on, x in ((first, p[0]), (last, p[-1])):
                if on:
                    ok = x == RM; bad += not ok; n_ok += ok
    for m in re.finditer(r"predicted (\d+) participants, (\S+) days", t):
        if int(m.group(1)) < 10:
            ok = m.group(2) == RM; bad += not ok; n_ok += ok
check(bad == 0 and n_ok == 46, f"tool results: every lowest/highest value, rare percentile and single-participant count is '{RM}' ({n_ok} places, {bad} left)")
left = sum(len(re.findall(r"just one participant, with (?!\[removed\])", b.get("thinking", "") + b.get("text", "")))
           for r in tr if r["kind"] == "assistant" for b in r["content"])
check(left == 0, "the model's reasoning: no number of days of a single participant")
h = hits(r"steps up to ~[\d,]+/min|distance up to ~[\d,]+ m/min|energy up to ~[\d,]+ cal/min", skip=("tools/make_public_copy.py", "tools/check_public_copy.py", "paper/analysis/si.py"))
check(not h, f"no sentence with the observed extremes of the channels{': ' + str(sorted(h)[:5]) if h else ''}")
row = texts[f"{NS}/info/DATA_DICTIONARY.md"]
check(all(l.split("|")[9].strip() == RM for l in row.split("\n") if re.match(r"\| (train|validation) \|", l)),
      "data dictionary: the longest record of each split is removed")
tj = [f for f in texts if os.path.basename(f) == "tasks.json"]
check(all(t.get(k) is None for f in tj for t in json.loads(texts[f]) for k in ("clip_lo", "clip_hi") if k in t),
      f"tasks.json ({len(tj)} copies): no clipping bound")

small = [f for f in texts if f.startswith("paper/generated/") and f.endswith(".json")
         and re.search(r'"positives":\s*[1-9]\s*[,}\n]', texts[f])]
check(not small, f"the paper's generated numbers hold no count of cases below ten{': ' + str(small) if small else ''}")
import hashlib
man = dict(l.rstrip("\n").split("  ", 1)[::-1] for l in open(os.path.join(ROOT, "MANIFEST.sha256"), encoding="utf-8"))
bad = [f for f in files if f != "MANIFEST.sha256"
       and man.get(f) != hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()]
check(not bad and len(man) == len(files) - 1, f"MANIFEST.sha256 lists every file with its current hash ({len(man)} files)"
      + (f"; out of date for {bad[:5]}" if bad else ""))

# rows of numbers: a line with very many numbers could be a participant's row. The known aggregate lines are the
# per-item metric lines of the logs and of the acceptance checks (32 items) and the per-network constants of
# models.json.
long = {}
for f, t in texts.items():
    if f.startswith(("paper/", "tools/")) or f.endswith(("models.json", "runs.csv", "task_sheet.csv")) or f.startswith("results/"):
        continue
    for l in t.split("\n"):
        if len(re.findall(r"(?<![A-Za-z_])[-+]?\d+\.?\d*", l)) >= 45 and not re.search(
                r"items:|age=|=\S+@|\| *[+-]?\d|per item \(metric / reference\):", l):
            long[f] = long.get(f, 0) + 1
check(not long, f"no line with 45 or more numbers outside the per-item metric lines{': ' + str(dict(list(long.items())[:5])) if long else ''}")

# ---------------------------------------------------------------------------------------------- 5. against the private folder
if PRIV:
    import csv as _csv
    real, anon = set(), set()
    for s in ("train", "validation", "test"):
        with open(os.path.join(PRIV, "data/derived/nn_raw_private", f"rows_{s}.csv"), newline="") as fh:
            for rec in _csv.DictReader(fh):
                real.add(rec["user_id"]); anon.add(rec["pid"])
    tok = re.compile(r"[A-Za-z0-9_-]{6,}")
    n_real = n_anon = 0
    for f, t in texts.items():
        ts = set(tok.findall(t))
        n_real += len(ts & real)
        n_anon += len((ts & anon) - ({EXAMPLE} if f == "src/build_nn_raw.py" else set()))
    check(n_real == 0, f"none of the {len(real):,} OpenMHC user ids occurs in any file")
    check(n_anon == 0, f"none of the {len(anon):,} anonymous participant ids occurs in any file (format example excepted)")
    for p in sorted({PRIV, os.path.dirname(PRIV), os.path.expanduser("~")}, key=len):
        h = hits(re.escape(p))
        check(not h, f"no path of the private folder or home folder ({len(p)} characters long)")
    user = os.path.basename(os.path.expanduser("~"))
    h = hits(r"(?<![A-Za-z])" + re.escape(user) + r"(?![A-Za-z])", skip=("paper/main.tex",))
    check(not h, f"the user name of the author's computer occurs nowhere{': ' + str(sorted(h)[:5]) if h else ''}")
    # the public record must equal the private one except for the removed places
    pv = [json.loads(l) for l in open(os.path.join(PRIV, NS, "run1/transcript.jsonl"), encoding="utf-8")]
    check(len(pv) == len(tr), f"transcript: the same number of records as the private one ({len(tr)})")
    import difflib
    split = lambda x: re.findall(r"\[removed\]|<project[a-z-]*>|<home>|[A-Za-z0-9_.]+|\S", x)
    MARKS = re.compile(r"\[removed\]|<project[a-z-]*>|<home>")
    SENT = "[observed ranges of steps, distance, heart rate and energy removed from this copy]."
    changed = other = marks = 0
    for a, b in zip(pv, tr):
        sa, sb = strings(a, [], skip=("signature", "public_copy")), strings(b, [], skip=("signature", "public_copy"))
        if sa == sb:
            continue
        changed += 1
        if len(sa) != len(sb):
            other += 1
            continue
        for x, y in zip(sa, sb):
            if x == y:
                continue
            tx, ty = split(x), split(y.replace(SENT, RM))
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, tx, ty, autojunk=False).get_opcodes():
                if op == "equal":
                    continue
                if op == "replace" and all(MARKS.fullmatch(w) for w in ty[j1:j2]):
                    marks += j2 - j1                      # private tokens replaced by a removal mark: as intended
                else:
                    other += 1                            # anything else must not happen
    check(other == 0 and changed == 12, f"transcript: {changed} records differ from the private ones, only at the "
          f"{marks} removal marks ({other} other differences)")
    n_same = 0; n_diff = []
    for f, t in texts.items():
        p = os.path.join(PRIV, f)
        if f.startswith((f"{NS}/work/", f"{NS}/run1/")) and os.path.exists(p) and not f.endswith("transcript.jsonl"):
            if open(p, encoding="utf-8").read() == t:
                n_same += 1
            else:
                n_diff.append(os.path.basename(f) if os.path.basename(f) in ("tasks.json", "NOTEBOOK.md") else f)
    kinds = sorted(set(n_diff))
    check(set(kinds) <= {"tasks.json", "NOTEBOOK.md", f"{NS}/work/jobs/j003_diag_handfeat/log.txt"},
          f"session and work files: {n_same} identical to the private ones; edited: {len(n_diff)} ({kinds})")

print(f"\n{'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' CHECK(S) FAILED'}")
sys.exit(1 if fails else 0)
