#!/usr/bin/env python3
"""Turn paper/generated/numbers.json into LaTeX: one macro per number used in the text, and the table bodies.

Run from the project root after make_numbers.py:   python -I paper/analysis/tex.py
Writes paper/generated/numbers.tex and paper/generated/table_*.tex. Every result in the manuscript (count, time, cost,
metric, interval) comes from here; settings quoted from the delivered code and figures quoted from cited work are
written in the text.
"""
import json, re

G = "paper/generated"
R = json.load(open(f"{G}/numbers.json"))
T, V, D, S = R["test"], R["validation"], R["development"], R["session"]  # R["energy"] is used further down
OURS = "fable_nn"
DOMS = ["Demographics", "Medical conditions & risk", "Vitals & blood biomarkers", "Mental well-being", "Sleep & lifestyle"]
DKEY = dict(zip(DOMS, ["Demo", "Med", "Vit", "Men", "Sleep"]))
MKEY = {"lsm2": "Lsm", "xgboost": "Xgb", "multirocket": "Mr", "wbm": "Wbm", "gru_d": "Gru", "chronos2": "Chr", "toto": "Toto",
        "linear": "Lin", OURS: "Ours"}
NAME = {"linear": "Linear (reference)", "multirocket": "MultiRocket", "xgboost": "XGBoost", "gru_d": "GRU-D", "lsm2": "LSM-2$^{*}$",
        "wbm": "WBM$^{*}$", "toto": "Toto (FT)", "chronos2": "Chronos-2 (FT)", OURS: "LLM-designed network (this work)"}
SHORT = {"linear": "Linear", "multirocket": "MultiRocket", "xgboost": "XGBoost", "gru_d": "GRU-D", "lsm2": "LSM-2", "wbm": "WBM",
         "toto": "Toto", "chronos2": "Chronos-2", OURS: "This work"}
macros = {}


def sg(x, nd=1):
    """Signed number for math mode."""
    return ("+" if round(x, nd) >= 0 else "-") + f"{abs(x):.{nd}f}"


def num(x, nd=3):
    return f"{x:.{nd}f}" if x >= 0 else "\\ensuremath{-}" + f"{abs(x):.{nd}f}"


def M(name, val):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in macros, name
    macros[name] = str(val)


def MS(name, x, nd=1):
    M(name, "\\ensuremath{" + sg(x, nd) + "}")


def MCI(name, x, lo_hi, nd=1):
    MS(name, x, nd); MS(name + "Lo", lo_hi[0], nd); MS(name + "Hi", lo_hi[1], nd)


WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def word(n):
    """Small counts in running text are spelled out."""
    return WORDS[n] if 0 <= n < len(WORDS) else f"{n:,}"


def cis(lo_hi, nd=1):
    return f"{sg(lo_hi[0], nd)} to {sg(lo_hi[1], nd)}"


# ------------------------------------------------------------------ test
m = T["methods"]
M("TestN", f"{T['n_participants']:,}"); M("TestDays", f"{T['days']['total']:,}"); M("Boot", f"{T['boot']:,}")
MCI("TestSkill", m[OURS]["skill"], m[OURS]["skill_ci"])
for k, key in MKEY.items():
    if k in (OURS, "linear"):
        continue
    MCI(f"{key}Skill", m[k]["skill"], m[k]["skill_ci"]); MCI(f"Diff{key}", m[k]["diff"], m[k]["diff_ci"])
for k in (OURS, "lsm2", "xgboost"):
    for d in DOMS:
        MCI(f"Dom{DKEY[d]}{MKEY[k]}", m[k]["domains"][d], m[k]["domains_ci"][d])
for d in DOMS:
    MCI(f"DDom{DKEY[d]}Lsm", m["lsm2"]["domain_diff"][d], m["lsm2"]["domain_diff_ci"][d])
for k in (OURS, "lsm2", "xgboost", "multirocket", "linear"):
    M(f"AvgRank{MKEY[k]}", f"{m[k]['avg_rank']:.1f}")
M("AvgRankLsmPublished", f"{m['lsm2']['avg_rank_published_only']:.1f}")
for a, b in (("NBest", "n_best"), ("NAboveLsm", "n_above_lsm2"), ("NSigAboveLsm", "n_sig_above_lsm2"), ("NSigBelowLsm", "n_sig_below_lsm2"),
             ("NSigAboveBest", "n_sig_above_best"), ("NSigBelowBest", "n_sig_below_best"), ("NAboveLinear", "n_above_linear"),
             ("NSigAboveLinear", "n_sig_above_linear"), ("NSigBelowLinear", "n_sig_below_linear")):
    M(a, T[b])
M("NBelowLinear", len(T["below_linear"])); M("NBelowLinearWord", word(len(T["below_linear"])))
M("NSigBelowLsmWord", word(T["n_sig_below_lsm2"])); M("NSigBelowLinearWord", word(T["n_sig_below_linear"]))
# banded tasks: the benchmark has ten, all five of mental well-being among them (the text says so in words)
BD = T["banded_by_domain"]
assert T["n_banded"] == 10 and BD["Mental well-being"] == 5, BD
M("NBanded", word(T["n_banded"]))
TK = {"age": "Age", "BiologicalSex": "Sex", "BMI_values": "Bmi", "BMI_categories": "BmiCat", "WeightKilograms": "Weight",
      "framingham_risk": "Fram", "Hypertension": "Htn", "GoSleepTime_categories": "Bed", "WakeUpTime_categories": "Wake",
      "sleep_time_categories": "SleepDur", "PH": "Ph", "Heart Failure or CHF": "Hf", "Ldl": "Ldl", "TotalCholesterol": "Chol",
      "SystolicBloodPressure": "Sbp", "Hdl": "Hdl", "Atrial fibrillation (Afib)": "Afib", "Diabetes": "Diab", "work": "Work",
      "vigorous_act": "Vig", "satisfiedwith_life": "Life", "blood_pressure_categories": "BpCat"}
tasks = {r["task"]: r for r in T["tasks"]}
for t, key in TK.items():
    r = tasks[t]
    for k in (OURS, "lsm2", "xgboost", "linear"):
        M(f"Met{key}{MKEY[k]}", num(r["metrics"][k]))
    M(f"Met{key}OursLo", num(r["ours_ci"][0])); M(f"Met{key}OursHi", num(r["ours_ci"][1]))
    M(f"N{key}", f"{r['n']:,}")
sens = T["sensitivity"]
for key, name in (("auroc", "SensAuroc"), ("no_weight_tasks", "SensNoWeight"), ("no_rare_tasks", "SensNoRare"),
                  ("no_banded_tasks", "SensNoBanded")):
    for k in (OURS, "lsm2", "xgboost"):
        MS(f"{name}{MKEY[k]}", sens[key][k]["skill"])
    MCI(f"{name}Diff", sens[key]["lsm2"]["diff"], sens[key]["lsm2"]["diff_ci"])
    MS(f"{name}DiffXgb", sens[key]["xgboost"]["diff"])
MCI("RefLsmOurs", sens["ref_lsm2"][OURS]["skill"], sens["ref_lsm2"][OURS]["skill_ci"])
MCI("RefXgbOurs", sens["ref_xgboost"][OURS]["skill"], sens["ref_xgboost"][OURS]["skill_ci"])
for d in DOMS:
    MS(f"RefLsmDom{DKEY[d]}", sens["ref_lsm2"][OURS]["domains"][d])
SL = "Sleep & lifestyle"; NBS = sens["no_banded_tasks"]
M("NSleepUnbandedWord", word(sum(r["domain"] == SL for r in T["tasks"]) - BD[SL]))
MS("SensNoBandedSleepOurs", NBS[OURS]["domains"][SL]); MS("SensNoBandedSleepLsm", NBS["lsm2"]["domains"][SL])
MCI("SensNoBandedSleepDiff", NBS[OURS]["domains"][SL] - NBS["lsm2"]["domains"][SL], NBS["lsm2"]["domain_diff_ci"][SL])
MS("SensNoWeightVitOurs", sens["no_weight_tasks"][OURS]["domains"]["Vitals & blood biomarkers"])
MS("SensNoWeightVitLsm", sens["no_weight_tasks"]["lsm2"]["domains"]["Vitals & blood biomarkers"])
BK = {"1": "One", "2-7": "Week", "8-49": "Month", "50+": "Long"}
for s in T["strata"]:
    b = BK[s["bucket"]]
    M(f"StrN{b}", f"{s['n']:,}")
    for t, key in (("age", "Age"), ("BiologicalSex", "Sex"), ("BMI_values", "Bmi"), ("WeightKilograms", "Weight")):
        for k in (OURS, "lsm2"):
            M(f"Str{key}{b}{MKEY[k]}", f"{s['items'][t][k]['v']:.2f}")
    for k in (OURS, "lsm2", "xgboost"):
        MS(f"StrSkill{b}{MKEY[k]}", s["skill"][k])
M("TestMedianDays", f"{T['days']['median']:.0f}")

# ------------------------------------------------------------------ validation, freeze, test run
sp = D["splits"]
M("ValN", f"{sp['validation']['n']:,}"); M("ValDays", f"{sp['validation']['days']:,}")
MS("ValSkill", V["skill"])
for d in DOMS:
    MS(f"ValDom{DKEY[d]}", V["domains"][d])
for i, c in enumerate(V["checks"]):
    MS("ValCheck" + ["One", "Two", "Three", "Four"][i], c["skill"])
M("NValChecks", len(V["checks"]))
M("PredSecondsVal", V["checks"][-1]["seconds"]); M("PredSecondsTest", V["test_run"]["seconds"])
M("PredMinutesTest", f"{V['test_run']['seconds'] / 60:.0f}")
M("FrozenFiles", V["freeze"]["n_files"])

# ------------------------------------------------------------------ development
assert D["n_train"] == sp["train"]["n"]
M("TrainN", f"{D['n_train']:,}"); M("TrainDays", f"{sp['train']['days']:,}"); M("NAnchor", f"{D['n_anchor']:,}"); M("NSingle", f"{D['n_single']:,}")
M("NHeldOut", f"{D['n_f01']:,}")
cv = D["cv"]
MCI("CvFinal", cv["v2"]["skill"], cv["v2"]["ci"]); MCI("CvSingle", cv["single"]["skill"], cv["single"]["ci"])
MCI("CvScratch", cv["scratch"]["skill"], cv["scratch"]["ci"]); MS("CvVOne", cv["v1"]["skill"])
MCI("CvDiffPre", cv["diff_single_scratch"]["v"], cv["diff_single_scratch"]["ci"])
MCI("CvDiffEns", cv["diff_v2_single"]["v"], cv["diff_v2_single"]["ci"])
cl = D["clean"]
MCI("CleanFull", cl["full"]["skill"], cl["full"]["ci"]); MS("CleanScratch", cl["scratch"]["skill"])
MS("CleanSingleA", cl["single_a"]["skill"]); MS("CleanSingleB", cl["single_b"]["skill"])
MCI("CleanDiffScratch", cl["diff_full_scratch"]["v"], cl["diff_full_scratch"]["ci"])
MCI("CleanDiffSingle", cl["diff_single_scratch"]["v"], cl["diff_single_scratch"]["ci"])
AK = {"pool5": "PoolFive", "pool60": "PoolSixty", "no_hr": "NoHr", "no_sleep_workout": "NoSleep", "no_phone": "NoPhone",
      "no_energy": "NoEnergy", "no_watch": "NoWatch", "transformer": "Transformer", "frozen": "Frozen", "cls": "Cls",
      "ep30": "EpThirty", "ep15": "EpFifteen", "ep5": "EpFive", "anchors1day": "OneDayAnchors", "scratch": "Scratch"}
for k, key in AK.items():
    MS(f"Abl{key}", cl[k]["skill"]); MCI(f"Abl{key}Diff", cl[k]["diff_full"], cl[k]["diff_full_ci"])
for k, key in (("full", "Full"), ("no_energy", "NoEnergy"), ("no_watch", "NoWatch"), ("pool60", "PoolSixty")):
    M(f"Bmi{key}", f"{cl[k]['items']['BMI_values']:.2f}"); M(f"Weight{key}", f"{cl[k]['items']['WeightKilograms']:.2f}")
    MS(f"Vitals{key}", cl[k]["domains"]["Vitals & blood biomarkers"]); M(f"AgeItem{key}", f"{cl[k]['items']['age']:.2f}")
for e in D["ensemble_size"]:
    MS("Ens" + ["One", "Two", "Three", "Four", "Five", "Six"][e["k"] - 1], e["mean"])
dh = D["diag_handfeat"]
MS("DiagHandFeat", dh if isinstance(dh, (int, float)) else dh["overall_skill_pct"])
for s in D["cv_strata"]:
    b = BK[s["bucket"]]
    M(f"CvStrN{b}", f"{s['n']:,}")
    for t, key in (("age", "Age"), ("BMI_values", "Bmi"), ("WeightKilograms", "Weight"), ("BiologicalSex", "Sex")):
        M(f"CvStr{key}{b}", f"{s[t]:.2f}")

# ------------------------------------------------------------------ session
M("Turns", S["turns"]); M("ToolCalls", S["tool_calls"]); M("Usd", f"{S['usd']:.2f}"); M("GpuHours", f"{S['gpu_hours']:.1f}")
M("WallHours", f"{S['wall_hours']:.1f}"); M("NJobs", S["jobs"]); M("NGpuJobs", S["gpu_jobs"]); M("NRuns", S["n_runs"])
M("NSupRuns", S["n_sup_runs"]); M("NPreRuns", S["n_pre_runs"]); M("PyFiles", S["py_files"]); M("PyLines", f"{S['py_lines']:,}")
tk = S["tokens"]
M("OutTokens", f"{tk['output']:,}"); M("ThinkTokens", f"{tk['thinking']:,}"); M("CacheReadMTokens", f"{tk['cache_read'] / 1e6:.1f}")
M("CacheWriteTokens", f"{tk['cache_write']:,}"); M("ResultChars", f"{S['result_chars']:,}")
for a, b in (("ToolShell", "shell"), ("ToolWait", "wait_job"), ("ToolWrite", "write_file"), ("ToolStart", "start_job"),
             ("ToolCheck", "check_deliverable"), ("ToolStop", "stop_job"), ("ToolFinish", "finish")):
    M(a, S["tools"].get(b, 0))
M("ToolCheckWord", word(S["tools"].get("check_deliverable", 0)))
M("BudgetUsd", S["brief_usd"]); M("CapUsd", f"{S['limits']['max_usd']:.0f}"); M("BudgetGpu", f"{S['limits']['gpu_hours']:.0f}")
M("JobHours", f"{S['limits']['job_hours']:.0f}"); M("ModelId", "\\texttt{" + S["model"] + "}")
# parameters per network: counted from the state dict of a delivered weight file (PyTorch is not in this environment)
M("ParamCount", "897,792"); M("NNets", S["final"]["n_networks"]); M("ReproGpuHours", f"{S['final']['gpu_hours']:.1f}")

# ------------------------------------------------------------------ additions: session time line, lists, energy strata
M("NRunFolders", S["n_run_folders"]); M("NPreFolders", S["n_pre_folders"])
for i, c in enumerate(S["checks"][:3]):
    M("HourCheck" + ["One", "Two", "Three"][i], f"{c['h']:.1f}")
tl = {r["run"]: r for r in S["timeline"]}
M("HourFirstPre", f"{tl['p01_con_f234']['h']:.1f}")
sc = [r["skill"] for r in S["timeline"] if r["kind"] == "cv5_scratch"]
M("NScratchRuns", len(sc)); MS("ScratchLo", min(sc)); MS("ScratchHi", max(sc))

# ------------------------------------------------------------------ data, model settings and comparisons named in the text
M("MedDaysTrain", f"{sp['train']['median_days']:.0f}"); M("MedDaysVal", f"{sp['validation']['median_days']:.0f}")
M("ShareSingleTrain", f"{100 * sp['train']['share_single']:.0f}"); M("TrainGB", f"{sp['train']['array_bytes'] / 1e9:.0f}")
M("GpuJobHours", f"{S['gpu_job_hours']:.1f}")
F = S["final"]; ce = F["config"][F["enc_runs"][0]]; cf = F["config"][F["ft_runs"][0]]
M("PreSteps", f"{ce['steps']:,}"); M("PreBatch", ce["B"]); M("PreNeg", ce["B"] // 4); M("PreNegMax", ce["B"] + ce["B"] // 4 - 1)
M("CleanPreSteps", f"{S['clean_pre_steps']:,}")
M("EncGpuHours", f"{sum(F['enc_gpu_hours']) / len(F['enc_gpu_hours']):.2f}")
M("FtEpochsWord", word(cf["epochs"])); M("FtDaysWord", word(cf["K"])); M("NEncWord", word(len(F["enc_runs"])))
M("NFoldsWord", word(len(cf["folds"].split(",")))); M("NPlanRunsWord", word(len(F["enc_runs"]) + len(F["ft_runs"])))
M("NValChecksWord", word(len(V["checks"])))
es = D["ensemble_size"]
MS("CvDiffEnsMean", es[-1]["mean"] - es[0]["mean"]); MS("CvDiffEnsMin", es[-1]["mean"] - es[0]["max"])
MS("CvDiffEnsMax", es[-1]["mean"] - es[0]["min"])
M("SeedGap", f"{abs(cl['single_a']['skill'] - cl['single_b']['skill']):.1f}")
for k, key in (("full", "Full"), ("no_energy", "NoEnergy")):
    MS(f"Demo{key}", cl[k]["domains"]["Demographics"]); MS(f"Sleep{key}", cl[k]["domains"]["Sleep & lifestyle"])
ABL_INPUT = ["pool5", "pool60", "no_sleep_workout", "no_hr", "no_phone", "no_energy", "no_watch"]
M("NAblationsWord", word(len(ABL_INPUT)))
for k in ("scratch", "frozen", "ep30"):
    MCI(f"Abl{AK[k]}DiffSingle", cl[k]["diff_single"], cl[k]["diff_single_ci"])


def names(rows):
    """Task names as running text: lower case except for abbreviations and proper names."""
    fix = {"Atrial Fibrillation": "atrial fibrillation", "Cardiovascular Disease": "cardiovascular disease",
           "Cerebrovascular Disease": "cerebrovascular disease", "Congenital Heart Disease": "congenital heart disease",
           "Hypertension": "hypertension", "Pulmonary Hypertension": "pulmonary hypertension", "Vascular Disease": "vascular disease",
           "Sleep Duration": "sleep duration", "Heart Failure / CHF": "heart failure", "Currently Employed": "employment",
           "Sleep Disorder Diagnosis": "sleep disorder diagnosis", "Coronary Artery Disease": "coronary artery disease",
           "Diabetes": "diabetes", "Framingham CVD Risk": "Framingham risk"}
    out = [fix.get(r["name"], r["name"]) for r in rows]
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1] if out else "none"


TT = T["tasks"]
M("BelowLinearList", names(sorted([r for r in TT if r["diff_linear"] < 0], key=lambda r: (r["domain"] != "Medical conditions & risk", r["name"]))))
M("SigBelowLsmList", names([r for r in TT if r["diff_lsm2_ci"][1] < 0]))
M("SigBelowLinearList", names([r for r in TT if r["diff_linear_ci"][1] < 0]))
M("SigBelowBestList", names([r for r in TT if r["diff_best_ci"][1] < 0]))
M("NdaysAgeRho", f"{R['energy']['train_ndays_age_rho']:.2f}")
M("NAboveLsmTinyWord", word(sum(0 < r["diff_lsm2"] < 0.001 for r in TT)))
med = [r for r in TT if r["domain"] == "Medical conditions & risk"]
M("MedSigAboveLinearList", names([r for r in med if r["diff_linear_ci"][0] > 0]))
M("MedSigBelowLinearList", names([r for r in med if r["diff_linear_ci"][1] < 0]))
M("NBinaryTasks", sum(r["type"] == "binary" for r in TT))
for k in (OURS, "lsm2"):
    MS(f"SensAurocMed{MKEY[k]}", sens["auroc"][k]["domains"]["Medical conditions & risk"])
# the runner-up of each domain (this work leads in all five)
DLOW = {"Demographics": "demographics", "Medical conditions & risk": "medical conditions and risk",
        "Vitals & blood biomarkers": "vitals and blood biomarkers", "Mental well-being": "mental well-being",
        "Sleep & lifestyle": "sleep and lifestyle"}
RUNNER = {"linear": "the linear reference", "lsm2": "LSM-2", "xgboost": "XGBoost", "multirocket": "MultiRocket", "wbm": "WBM",
          "gru_d": "GRU-D", "toto": "Toto", "chronos2": "Chronos-2"}
ru = {}
for d in DOMS:
    rk = sorted(m, key=lambda k: -m[k]["domains"][d])
    assert rk[0] == OURS, d
    ru[d] = rk[1]
grp = {}
for d in DOMS:
    grp.setdefault(ru[d], []).append(DLOW[d])
def andlist(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
items = sorted(grp.items(), key=lambda kv: len(kv[1]))
M("DomRunnerUpList", "; ".join(f"{RUNNER[k]} in the other {word(len(v))}" if i == len(items) - 1 and len(v) >= 3 and len(items) > 1
                               else f"{RUNNER[k]} in {andlist(v)}" for i, (k, v) in enumerate(items)))
E = R["energy"]
ek = {(r["task"], r["stratum"]): r for r in E["test"]}
for t, key in (("WeightKilograms", "Weight"), ("BMI_values", "Bmi"), ("age", "Age")):
    for st, sk in (("with", "With"), ("without", "Without")):
        r = ek[(t, st)]
        if t == "WeightKilograms":
            M(f"EnN{sk}", f"{r['n']:,}")
        for k in (OURS, "lsm2", "xgboost", "linear"):
            M(f"En{key}{sk}{MKEY[k]}", num(r[k]["v"], 2))
M("EnTestShare", f"{100 * E['test_with_energy'] / E['test_n']:.0f}")
M("EnTestWithout", E["test_without_energy"]); M("EnTestWithoutNoWatch", E["test_without_energy_no_watch"])
M("LsmSkillPlain", f"{m['lsm2']['skill']:.1f}")
for k in (OURS, "lsm2", "xgboost"):      # share of the overall skill that goes when the three body-size tasks are left out
    M(f"WeightShare{MKEY[k]}", f"{100 * (1 - sens['no_weight_tasks'][k]['skill'] / m[k]['skill']):.0f}")
if "train" in E:
    tk = {(r["task"], r["stratum"]): r for r in E["train"]}
    M("EnTrainWeightWith", num(tk[("WeightKilograms", "with")]["v"], 2)); M("EnTrainWeightWithout", num(tk[("WeightKilograms", "without")]["v"], 2))
    M("EnTrainShare", f"{100 * E['train_with_energy'] / E['train_n']:.0f}")
L = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
     "Task (metric) & Watch energy data & $n$ & This work & LSM-2 & XGBoost & Linear \\\\", "\\midrule"]
for t, lab in (("WeightKilograms", "Body weight ($r$)"), ("BMI_values", "BMI ($r$)"), ("BMI_categories", "BMI category ($\\rho$)"), ("age", "Age ($r$)")):
    for st, sl in (("with", "at least one day"), ("without", "none")):
        r = ek[(t, st)]
        cells = " & ".join(f"{num(r[k]['v'], 2)} ({num(r[k]['ci'][0], 2)} to {num(r[k]['ci'][1], 2)})" for k in (OURS, "lsm2", "xgboost", "linear"))
        L.append(f"{lab if st == 'with' else ''} & {sl} & {r['n']:,} & {cells} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_energy.tex", "w").write("\n".join(L) + "\n")

with open(f"{G}/numbers.tex", "w") as f:
    f.write("% Generated by paper/analysis/tex.py from numbers.json. Do not edit.\n")
    for k in sorted(macros):
        f.write(f"\\newcommand{{\\{k}}}{{{macros[k]}}}\n")

# ------------------------------------------------------------------ tables
def bold(s, on):
    return f"{{\\boldmath\\bfseries {s}}}" if on else s


order = sorted(m, key=lambda k: -m[k]["skill"])
best_dom = {d: max(m, key=lambda k: m[k]["domains"][d]) for d in DOMS}
best_rank = min(m, key=lambda k: m[k]["avg_rank"])
L = ["\\begin{tabular}{@{}lrrrrrrrr@{}}", "\\toprule",
     "Method & \\multicolumn{1}{c}{Skill} & \\multicolumn{1}{c}{Rank} & \\multicolumn{5}{c}{Skill by domain (\\%)} & \\multicolumn{1}{c}{This work minus} \\\\",
     "\\cmidrule(lr){4-8}",
     " & \\multicolumn{1}{c}{\\% (95\\% CI)} & & Demo. & Medical & Vitals & Mental & Sleep & \\multicolumn{1}{c}{method (95\\% CI)} \\\\", "\\midrule"]
for k in order:
    r = m[k]
    sk = "0.0" if k == "linear" else f"${sg(r['skill'])}$ (${sg(r['skill_ci'][0])}$ to ${sg(r['skill_ci'][1])}$)"
    doms = " & ".join(("0.0" if k == "linear" else bold(f"${sg(r['domains'][d])}$", best_dom[d] == k)) for d in DOMS)
    diff = "--" if k == OURS else f"${sg(r['diff'])}$ (${sg(r['diff_ci'][0])}$ to ${sg(r['diff_ci'][1])}$)"
    L.append(f"{NAME[k]} & {bold(sk, k == order[0])} & {bold(f'{r['avg_rank']:.1f}', k == best_rank)} & {doms} & {diff} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_main.tex", "w").write("\n".join(L) + "\n")

rows = [("full", "All 19 channels, every minute"), ("pool5", "5-minute block means"), ("pool60", "60-minute block means"),
        ("no_sleep_workout", "Sleep and workout channels blanked"), ("no_hr", "Watch heart rate blanked"),
        ("no_phone", "iPhone channels blanked"), ("no_energy", "Watch active energy blanked"), ("no_watch", "All watch channels blanked")]
rows = [r for r in rows if r[0] == "full" or r[0] in ABL_INPUT]
rows = [(k, "Four watch channels blanked" if k == "no_watch" else lab) for k, lab in rows]
rows2 = [("single_a", "One fine-tuning run (8 epochs)$^{\\dagger}$"),
         ("scratch", "No pre-training (from scratch, 30 epochs)$^{\\dagger}$"),
         ("frozen", "Frozen pre-trained encoder, head only (15 epochs)$^{\\dagger}$"),
         ("ep30", "30 fine-tuning epochs in place of 8$^{\\dagger}$"), ("cls", "Identity-classification pre-training"),
         ("transformer", "Transformer day encoder (best of four learning rates)")]
L = ["\\begin{tabular}{@{}lrrrrrrrrr@{}}", "\\toprule",
     " & \\multicolumn{1}{c}{Skill} & \\multicolumn{1}{c}{Difference} & \\multicolumn{5}{c}{Skill by domain (\\%)} & \\multicolumn{2}{c}{Pearson $r$} \\\\",
     "\\cmidrule(lr){4-8}\\cmidrule(lr){9-10}",
     " & \\multicolumn{1}{c}{(\\%)} & \\multicolumn{1}{c}{(95\\% CI)} & Demo. & Medical & Vitals & Mental & Sleep & BMI & Age \\\\", "\\midrule",
     "\\multicolumn{10}{@{}l}{\\emph{Input ablations}} \\\\"]


def abl_row(k, label):
    """Input ablations and two-run variants: difference from the full-input ensemble; single runs ($^\\dagger$): from
    the matched single run."""
    r = cl[k]
    single = "dagger" in label
    if k in ("full", "single_a"):
        diff = "--"
    else:
        d, ci_ = (r["diff_single"], r["diff_single_ci"]) if single else (r["diff_full"], r["diff_full_ci"])
        diff = f"${sg(d)}$ (${sg(ci_[0])}$ to ${sg(ci_[1])}$)"
    doms = " & ".join(f"${sg(r['domains'][d])}$" for d in DOMS)
    return f"\\quad {label} & ${sg(r['skill'])}$ & {diff} & {doms} & {r['items']['BMI_values']:.2f} & {r['items']['age']:.2f} \\\\"


L += [abl_row(k, lab) for k, lab in rows]
L += ["\\addlinespace", "\\multicolumn{10}{@{}l}{\\emph{Training and architecture variants (full input)}} \\\\"]
L += [abl_row(k, lab) for k, lab in rows2]
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_ablation.tex", "w").write("\n".join(L) + "\n")

# supplementary: per-task metrics of all methods on the test split
cols = list(order)                      # the order of Table 1
L = ["\\begin{tabular}{@{}llr" + "r" * len(cols) + "l@{}}", "\\toprule",
     "Task & Metric & $n$ & " + " & ".join(SHORT[c] for c in cols) + " & 95\\% CI (this work) \\\\", "\\midrule"]
for d in DOMS:
    L.append(f"\\multicolumn{{{len(cols) + 4}}}{{@{{}}l}}{{\\emph{{{d.replace('&', chr(92) + '&')}}}}} \\\\")
    for r in T["tasks"]:
        if r["domain"] != d:
            continue
        best = max(cols, key=lambda c: r["metrics"][c])
        cells = " & ".join(bold(num(r["metrics"][c]), c == best) for c in cols)
        mn = {"AUPRC": "AUPRC", "Spearman": "Spearman", "Pearson": "Pearson"}[r["metric_name"]]
        L.append(f"\\quad {r['name']} & {mn} & {r['n']:,} & {cells} & {num(r['ours_ci'][0])} to {num(r['ours_ci'][1])} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_tasks.tex", "w").write("\n".join(L) + "\n")

# supplementary: validation per item (final acceptance check)
L = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule", "Task & Metric & $n$ & This work & Linear reference \\\\", "\\midrule"]
pretty = {r["task"]: r["name"] for r in T["tasks"]}
vi = {r["task"]: r for r in V["items"]}
for d in DOMS:
    L.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{d.replace('&', chr(92) + '&')}}}}} \\\\")
    for r in T["tasks"]:
        if r["domain"] == d:
            v = vi[r["task"]]
            L.append(f"\\quad {pretty[r['task']]} & {v['metric_name']} & {v['n']:,} & {num(v['metric'])} & {num(v['reference'])} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_validation.tex", "w").write("\n".join(L) + "\n")

# supplementary: sensitivity analyses
NT = len(TT); NB = sum(r["type"] == "binary" for r in TT)
SN = [("main", f"Benchmark definition ({NT} tasks, AUPRC for binary tasks)"), ("auroc", f"AUROC instead of AUPRC for the {NB} binary tasks"),
      ("no_rare_tasks", f"Without the four rarest conditions ({NT - 4} tasks)"), ("no_weight_tasks", f"Without body weight, BMI and BMI category ({NT - 3} tasks)"),
      ("no_banded_tasks", f"Without the {word(T['n_banded'])} banded tasks ({NT - T['n_banded']} tasks)")]
MED = "Medical conditions & risk"
L = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
     " & \\multicolumn{4}{c}{Skill (\\%)} & \\multicolumn{2}{c}{Medical domain (\\%)} \\\\",
     "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
     "Scoring variant & This work & LSM-2 & XGBoost & This work minus LSM-2 (95\\% CI) & This work & LSM-2 \\\\", "\\midrule"]
for key, lab in SN:
    if key == "main":
        v = m
    else:
        v = sens[key]
    a, b, c, dd, dci = v[OURS]["skill"], v["lsm2"]["skill"], v["xgboost"]["skill"], v["lsm2"]["diff"], v["lsm2"]["diff_ci"]
    md = f"${sg(v[OURS]['domains'][MED])}$ & ${sg(v['lsm2']['domains'][MED])}$" if MED in v[OURS]["domains"] else "-- & --"
    L.append(f"{lab} & ${sg(a)}$ & ${sg(b)}$ & ${sg(c)}$ & ${sg(dd)}$ (${sg(dci[0])}$ to ${sg(dci[1])}$) & {md} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_sensitivity.tex", "w").write("\n".join(L) + "\n")

# supplementary: by length of record (test split)
L = ["\\begin{tabular}{@{}lrrrrrrrrr@{}}", "\\toprule",
     "Days of data & $n$ & \\multicolumn{2}{c}{Age ($r$)} & \\multicolumn{2}{c}{Sex (AUPRC)} & \\multicolumn{2}{c}{BMI ($r$)} & \\multicolumn{2}{c}{Body weight ($r$)} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
     " & & This work & LSM-2 & This work & LSM-2 & This work & LSM-2 & This work & LSM-2 \\\\", "\\midrule"]
for s in T["strata"]:
    c = " & ".join(f"{s['items'][t][k]['v']:.2f}" for t in ("age", "BiologicalSex", "BMI_values", "WeightKilograms") for k in (OURS, "lsm2"))
    L.append(f"{s['bucket'].replace('-', '--')} & {s['n']:,} & {c} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{G}/table_strata.tex", "w").write("\n".join(L) + "\n")

# supplementary: all recorded training runs
import pandas as pd
runs = pd.read_csv("data/derived/nn_session/work/runs.csv")
L = ["\\begin{longtable}{@{}lllrrr@{}}",
     "\\caption{The runs of the session as listed in the LLM's run table.}\\label{tab:runs}\\\\",
     "\\toprule", "Run & Script & Folds scored & Seed & GPU-hours & Skill (\\%) \\\\", "\\midrule", "\\endfirsthead",
     "\\toprule", "Run & Script & Folds scored & Seed & GPU-hours & Skill (\\%) \\\\", "\\midrule", "\\endhead"]
for _, r in runs.iterrows():
    sk = "--" if pd.isna(r["cv_skill"]) else f"${sg(float(r['cv_skill']), 2)}$"
    fo = "pre-training" if str(r["script"]).startswith("pretrain") else str(r["folds"]).replace(",", ", ")
    if str(r["script"]).startswith("pretrain"):
        fo = "(pre-trained on " + str(r["folds"]).replace(",", ", ") + ")"
    L.append(f"\\texttt{{{str(r['run']).replace('_', chr(92) + '_')}}} & \\texttt{{{str(r['script']).replace('_', chr(92) + '_')}}} & {fo} & {int(r['seed'])} & {float(r['gpu_h']):.2f} & {sk} \\\\")
L += ["\\bottomrule", "\\end{longtable}"]
open(f"{G}/table_runs.tex", "w").write("\n".join(L) + "\n")
print(f"{len(macros)} macros, 7 tables written to {G}/")
