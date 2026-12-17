#!/usr/bin/env python3
"""Every number, table cell and figure input of the manuscript, computed from the saved results. Aggregates only.

Run from the project root (the folder that holds paper/, src/ and data/):
    python -I paper/analysis/make_numbers.py [--boot 1000] [--only test,session]
(--only recomputes the named parts and reuses the saved paper/generated/part_*.json of the others)

Reads
  data/derived/nn_session/run1/test/pred_test.csv    the single test run of the frozen model
  data/openmhc_leaderboard/downstream/*.parquet      published per-person test predictions of the benchmark's methods
  data/derived/nn_session/run1/                      session record (state, transcript, acceptance checks, freeze)
  data/derived/nn_session/work/                      the model's own run folders (out-of-fold scores, logs)
  data/derived/nn_raw/                               people tables and training labels (never printed)
Writes
  paper/generated/numbers.json                       everything below, for tex.py and figures.py

Test statistics use the scorer of src/score_predictions.py (same formula, same bootstrap draws, seed 42), extended to
keep per-task and per-domain replicates. Everything marked "post hoc" was specified after the test result was known
and changes no model. Development numbers are recomputed here from the saved out-of-fold scores of the runs, with the
session's own scoring module, as an independent check of what the model wrote in its notebook.
"""
import calendar, collections, glob, hashlib, importlib.util, json, os, re, sys, time, warnings
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from mhc_scoring import metric, skill, DOMAIN, DOMAINS, TAB, load_published, METHODS, PAPER_NAME

warnings.filterwarnings("ignore")
OURS = "fable_nn"
RUN = "data/derived/nn_session/run1"
WORK = "data/derived/nn_session/work"
RAW = "data/derived/nn_raw"
OUT = "paper/generated"
EPS = 1e-9
# Git does not keep file times, and the public copy holds a redacted transcript: tools/make_public_copy.py stores
# the finish times of the runs (file times of the original run folders) and the length of the original tool results
# in PUBLIC_COPY.json, and they are taken from there when that file is present.
PC = json.load(open("PUBLIC_COPY.json")) if os.path.exists("PUBLIC_COPY.json") else {}
BOOT = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 1000
TASKS = list(TAB["task"])                      # benchmark order: by domain
PRETTY = dict(zip(TAB["task"], TAB["paper_name"]))
METRIC_NAME = dict(zip(TAB["task"], TAB["metric"]))
NAMES = METHODS + [OURS]
WEIGHT_TASKS = ["BMI_values", "BMI_categories", "WeightKilograms"]
RARE_TASKS = ["Congenital Heart", "Heart Failure or CHF", "PH", "Peripheral/Systemic Vascular Disease"]
BUCKETS = [("1", 1, 1), ("2-7", 2, 7), ("8-49", 8, 49), ("50+", 50, 10 ** 9)]
BUCKET_TASKS = ["age", "BiologicalSex", "BMI_values", "WeightKilograms"]
BUCKET_METHODS = ["linear", "xgboost", "lsm2", OURS]


def ts(s):
    """Seconds since the epoch of a time written by the harness: local time of the author's computer, UTC+01:00."""
    return calendar.timegm(time.strptime(s, "%Y-%m-%d %H:%M:%S")) - 3600


def pct(x, q):
    return float(np.nanpercentile(x, q))


def ci(x):
    return [pct(x, 2.5), pct(x, 97.5)]


def guarded(m):
    return {t: (min(v, 1 - EPS) if np.isfinite(v) else v) for t, v in m.items()}


def skill_sub(m_model, m_ref, tasks):
    """Aggregate and per-domain skill restricted to a task subset (fractions)."""
    return skill({t: m_model[t] for t in tasks}, {t: m_ref[t] for t in tasks})


def avg_rank(per, names, tasks):
    """Average rank (1 = best) as the benchmark defines it (OpenMHC, Table 2): the methods are ranked within each task
    where every method has a finite metric, the ranks are averaged within each domain and these domain averages are
    averaged over the domains, so that every domain has the same weight, as in the skill score."""
    by_dom = {}
    for t in tasks:
        v = np.array([per[n][t] for n in names], float)
        if np.isfinite(v).all():
            by_dom.setdefault(DOMAIN[t], []).append(rankdata(-v, method="average"))
    if not by_dom:
        return {n: np.nan for n in names}
    return dict(zip(names, np.mean([np.mean(r, axis=0) for r in by_dom.values()], axis=0)))


# ------------------------------------------------------------------------------------------------ test set
def test_analysis():
    pub = load_published()
    P = pd.read_csv(f"{RUN}/test/pred_test.csv", index_col=0)
    ix = pd.read_csv("data/derived/requests_zs_v0.2_full/test_index.csv")
    uid = dict(zip(ix["custom_id"], ix["user_id"].astype(str)))
    nd = pd.read_parquet(f"{RAW}/test/people.parquet")
    ndays = {uid[p]: int(n) for p, n in zip(nd["pid"], nd["n_days"])}
    P.index = [uid[c] for c in P.index]
    ttype = {}
    for t in TASKS:
        g = pub[t]
        z = P.reindex(g.index)[t].to_numpy(float)
        assert np.isfinite(z).all(), t
        g[OURS] = z
        ttype[t] = str(g["task_type"].iloc[0])
    users = sorted(set().union(*[set(g.index) for g in pub.values()]))
    assert len(users) == len(P) == 1762
    pos = {u: i for i, u in enumerate(users)}
    nd_u = np.array([ndays[u] for u in users])
    bucket_u = np.full(len(users), -1)
    for k, (_, lo, hi) in enumerate(BUCKETS):
        bucket_u[(nd_u >= lo) & (nd_u <= hi)] = k
    arr = {t: (ttype[t], pub[t]["y"].to_numpy(float), {n: pub[t][n].to_numpy(float) for n in NAMES},
               np.array([pos[u] for u in pub[t].index])) for t in TASKS}

    def metrics_on(sel_of, kind="main"):
        """{method: {task: metric}} on index selections sel_of[t] (None = whole cohort)."""
        out = {n: {} for n in NAMES}
        for t in TASKS:
            ty, y, Pn, _ = arr[t]
            sel = sel_of.get(t) if sel_of else None
            yy = y if sel is None else y[sel]
            for n in NAMES:
                pp = Pn[n] if sel is None else Pn[n][sel]
                if len(yy) < 3:
                    out[n][t] = np.nan
                elif kind == "auroc" and ty == "binary":
                    out[n][t] = roc_auc_score(yy.astype(int), pp) if len(np.unique(yy)) > 1 else np.nan
                else:
                    out[n][t] = metric(ty, yy, pp)
        return out

    per = metrics_on(None)
    per_auc = metrics_on(None, "auroc")
    pt = {n: skill(per[n], per["linear"]) for n in NAMES}
    # consistency with the pre-specified scorer's saved output
    saved = pd.read_csv("results/fable_nn_test_skill.csv").set_index("method")["skill_vs_linear_pct"]
    for n in NAMES:
        assert abs(round(100 * pt[n][0], 1) - saved[n]) < 0.051, (n, pt[n][0], saved[n])

    draws = np.random.default_rng(42).integers(0, len(users), size=(BOOT, len(users)))
    nN, nT = len(NAMES), len(TASKS)
    MB = np.full((BOOT, nN, nT), np.nan); AB = np.full((BOOT, nN, nT), np.nan)
    bucket_idx = {t: bucket_u[arr[t][3]] for t in BUCKET_TASKS}
    KB = np.full((BOOT, len(BUCKETS), len(BUCKET_TASKS), len(BUCKET_METHODS)), np.nan)
    t0 = time.time()
    for b in range(BOOT):
        c = np.bincount(draws[b], minlength=len(users))
        sel_of = {t: np.repeat(np.arange(len(arr[t][3])), c[arr[t][3]]) for t in TASKS}
        m = metrics_on(sel_of); a = metrics_on(sel_of, "auroc")
        for i, n in enumerate(NAMES):
            MB[b, i] = [m[n][t] for t in TASKS]; AB[b, i] = [a[n][t] for t in TASKS]
        for j, t in enumerate(BUCKET_TASKS):
            ty, y, Pn, _ = arr[t]
            for k in range(len(BUCKETS)):
                s = sel_of[t][bucket_idx[t][sel_of[t]] == k]
                if len(s) >= 10:
                    for q, n in enumerate(BUCKET_METHODS):
                        KB[b, k, j, q] = metric(ty, y[s], Pn[n][s])
    print(f"bootstrap: {BOOT} replicates in {time.time() - t0:.0f} s")

    def boot_skill(M, tasks=TASKS, ref="linear"):
        """Replicate-wise aggregate skill (%) and domain skills for every method."""
        S = {n: [] for n in NAMES}; D = {n: {d: [] for d in DOMAINS} for n in NAMES}; RK = {n: [] for n in NAMES}
        for b in range(M.shape[0]):
            mb = {n: guarded(dict(zip(TASKS, M[b, i]))) for i, n in enumerate(NAMES)}
            for n in NAMES:
                s, dom = skill_sub(mb[n], mb[ref], tasks)
                S[n].append(100 * s)
                for d in DOMAINS:
                    D[n][d].append(100 * dom[d])
            r = avg_rank(mb, NAMES, tasks)
            for n in NAMES:
                RK[n].append(r[n])
        return ({n: np.array(v) for n, v in S.items()}, {n: {d: np.array(v) for d, v in D[n].items()} for n in NAMES},
                {n: np.array(v) for n, v in RK.items()})

    S, D, RK = boot_skill(MB)
    rank0 = avg_rank(per, NAMES, TASKS)
    rank8 = avg_rank(per, METHODS, TASKS)
    res = {"n_participants": len(users), "boot": BOOT, "methods": {}}
    for n in NAMES:
        res["methods"][n] = {
            "name": PAPER_NAME.get(n, "This work"), "skill": 100 * pt[n][0], "skill_ci": ci(S[n]),
            "domains": {d: 100 * pt[n][1][d] for d in DOMAINS}, "domains_ci": {d: ci(D[n][d]) for d in DOMAINS},
            "avg_rank": float(rank0[n]), "avg_rank_ci": ci(RK[n]),
            "avg_rank_published_only": float(rank8[n]) if n in rank8 else None,
            "diff": 100 * (pt[OURS][0] - pt[n][0]), "diff_ci": ci(S[OURS] - S[n]),
            "domain_diff": {d: 100 * (pt[OURS][1][d] - pt[n][1][d]) for d in DOMAINS},
            "domain_diff_ci": {d: ci(D[OURS][d] - D[n][d]) for d in DOMAINS}}
    # per task
    io = NAMES.index(OURS); tasks_out = []
    for j, t in enumerate(TASKS):
        ty, y, _, _ = arr[t]
        others = {n: per[n][t] for n in METHODS}
        best = max(others, key=others.get); ib = NAMES.index(best); il = NAMES.index("linear"); ilsm = NAMES.index("lsm2")
        row = {"task": t, "name": PRETTY[t], "domain": DOMAIN[t], "type": ty, "metric_name": METRIC_NAME[t], "n": int(len(y)),
               # the number of cases, only when it is at least 10 (smaller counts of a condition are not written out)
               "positives": int(y.sum()) if ty == "binary" and y.sum() >= 10 else None,
               "metrics": {n: float(per[n][t]) for n in NAMES}, "ours_ci": ci(MB[:, io, j]),
               "best_published": best, "diff_best": float(per[OURS][t] - per[best][t]),
               "diff_best_ci": ci(MB[:, io, j] - MB[:, ib, j]),
               "diff_linear": float(per[OURS][t] - per["linear"][t]), "diff_linear_ci": ci(MB[:, io, j] - MB[:, il, j]),
               "diff_lsm2": float(per[OURS][t] - per["lsm2"][t]), "diff_lsm2_ci": ci(MB[:, io, j] - MB[:, ilsm, j]),
               "rank_of_ours": int(rankdata([-per[n][t] for n in NAMES], method="min")[io]),
               "auroc": {n: (float(per_auc[n][t]) if ty == "binary" else None) for n in NAMES}}
        row["tskill"] = {n: float(100 * (1 - (1 - per[n][t]) / (1 - per["linear"][t]))) for n in NAMES}
        row["tskill_ci"] = {n: ci(100 * (1 - (1 - MB[:, NAMES.index(n), j]) / (1 - MB[:, il, j]))) for n in (OURS, "lsm2", "xgboost")}
        tasks_out.append(row)
    res["tasks"] = tasks_out
    res["n_best"] = sum(r["rank_of_ours"] == 1 for r in tasks_out)
    res["n_above_linear"] = sum(r["diff_linear"] > 0 for r in tasks_out)
    res["n_above_lsm2"] = sum(r["diff_lsm2"] > 0 for r in tasks_out)
    res["n_sig_above_lsm2"] = sum(r["diff_lsm2_ci"][0] > 0 for r in tasks_out)
    res["n_sig_below_lsm2"] = sum(r["diff_lsm2_ci"][1] < 0 for r in tasks_out)
    res["n_sig_above_best"] = sum(r["diff_best_ci"][0] > 0 for r in tasks_out)
    res["n_sig_below_best"] = sum(r["diff_best_ci"][1] < 0 for r in tasks_out)
    res["n_sig_above_linear"] = sum(r["diff_linear_ci"][0] > 0 for r in tasks_out)
    res["n_sig_below_linear"] = sum(r["diff_linear_ci"][1] < 0 for r in tasks_out)
    res["below_linear"] = [r["name"] for r in tasks_out if r["diff_linear"] < 0]

    # ---- post hoc sensitivity analyses (no model changed) ----
    sens = {}

    def variant(key, M0, M, tasks, ref="linear"):
        p = {n: skill_sub(M0[n], M0[ref], tasks) for n in NAMES}
        Sv, Dv, _ = boot_skill(M, tasks, ref)
        sens[key] = {n: {"skill": 100 * p[n][0], "skill_ci": ci(Sv[n]), "diff": 100 * (p[OURS][0] - p[n][0]),
                         "diff_ci": ci(Sv[OURS] - Sv[n]), "domains": {d: 100 * p[n][1][d] for d in DOMAINS},
                         "domain_diff_ci": {d: ci(Dv[OURS][d] - Dv[n][d]) for d in DOMAINS}} for n in NAMES}
        sens[key]["n_tasks"] = len(tasks)

    # Banded (ordinal) tasks: the released predictions of the eight published methods, the reference included, are
    # whole-number bands; the frozen model gives a continuous score (an average of standardised network scores).
    # The Spearman correlation is lowered by ties, so the comparison on these tasks favours a continuous score.
    BANDED = [t for t in TASKS if ttype[t] == "ordinal"]
    assert all(np.allclose(pub[t][n], np.round(pub[t][n])) for t in BANDED for n in METHODS), "published bands"
    assert all(len(np.unique(pub[t][OURS])) > 50 for t in BANDED), "the model's banded output is continuous"
    res["n_banded"] = len(BANDED)
    res["banded_by_domain"] = {d: sum(DOMAIN[t] == d for t in BANDED) for d in DOMAINS}

    variant("auroc", per_auc, AB, TASKS)
    variant("no_weight_tasks", per, MB, [t for t in TASKS if t not in WEIGHT_TASKS])
    variant("no_rare_tasks", per, MB, [t for t in TASKS if t not in RARE_TASKS])
    variant("no_banded_tasks", per, MB, [t for t in TASKS if t not in BANDED])
    variant("ref_lsm2", per, MB, TASKS, ref="lsm2")
    variant("ref_xgboost", per, MB, TASKS, ref="xgboost")
    res["sensitivity"] = sens

    # ---- post hoc: by length of record ----
    strata = []
    for k, (lab, lo, hi) in enumerate(BUCKETS):
        row = {"bucket": lab, "n": int((bucket_u == k).sum()), "items": {}}
        sel_of = {t: np.where(bucket_u[arr[t][3]] == k)[0] for t in TASKS}
        m = metrics_on(sel_of)
        for j, t in enumerate(BUCKET_TASKS):
            row["items"][t] = {"n": int(len(sel_of[t])),
                               **{n: {"v": float(m[n][t]), "ci": ci(KB[:, k, j, q])} for q, n in enumerate(BUCKET_METHODS)}}
        # skill inside the stratum, reference = Linear inside the stratum (as the benchmark does for subgroups);
        # only tasks with at least 100 scored participants in the stratum
        big = [t for t in TASKS if len(sel_of[t]) >= 100 and all(np.isfinite(m[n][t]) for n in NAMES)]
        row["n_tasks_in_skill"] = len(big)
        row["skill"] = {n: 100 * skill_sub(m[n], m["linear"], big)[0] for n in BUCKET_METHODS}
        strata.append(row)
    res["strata"] = strata
    res["days"] = {"total": int(nd_u.sum()), "median": float(np.median(nd_u))}
    return res


# ------------------------------------------------------------------------------------------------ validation
def validation_analysis():
    recs = [json.load(open(p)) for p in sorted(glob.glob(f"{RUN}/acceptance_[0-9][0-9].json"))]
    out = {"checks": [{"run": r["run"], "time": r["time"], "final_call": r["final_call"], "seconds": r["seconds"],
                       "skill": r["score"]["overall_skill_pct"], "domains": r["score"]["domain_skill_pct"]} for r in recs]}
    out["items"] = recs[-1]["score"]["items"]
    out["skill"] = recs[-1]["score"]["overall_skill_pct"]; out["domains"] = recs[-1]["score"]["domain_skill_pct"]
    fz = json.load(open(f"{RUN}/FREEZE.json"))
    out["freeze"] = {"frozen": fz["frozen"], "n_files": len(fz["files_sha256"])}
    tr = json.load(open(f"{RUN}/test/run.json"))
    out["test_run"] = {k: tr[k] for k in ("seconds", "rows", "time", "pred_sha256")}
    # The author's re-implementation of the linear reference (src/linear_baseline.py), whose validation metrics are
    # the reference of every validation score: its test metric of every task, against the benchmark's published one.
    a = pd.read_csv("results/linear_baseline_full.csv").set_index("task")["linear"]
    b = pd.read_csv("results/openmhc_paper_table27.csv").set_index("task")["Linear"]
    assert sorted(a.index) == sorted(b.index) == sorted(TASKS)
    assert all(abs(round(float(a[t]), 3) - float(b[t])) < 1e-9 for t in TASKS), "re-implementation differs"
    out["linear_reimplementation_test"] = {"n_tasks_equal_at_3_decimals": len(TASKS),
                                           "metric": {t: round(float(a[t]), 4) for t in TASKS},
                                           "published": {t: float(b[t]) for t in TASKS}}
    return out


# ------------------------------------------------------------------------------------------------ development
def development_analysis():
    spec = importlib.util.spec_from_file_location("nn_score", "data/derived/nn_session/info/score.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    sheet = pd.read_csv("data/derived/nn_session/info/task_sheet.csv")
    tnames = list(sheet["task"]); ttype = dict(zip(sheet["task"], sheet["type"])); dom = dict(zip(sheet["task"], sheet["domain"]))
    ref = dict(zip(sheet["task"], sheet["linear_validation_metric"].astype(float)))
    ppl = pd.read_parquet(f"{RAW}/train/people.parquet")
    lab = pd.read_parquet(f"{RAW}/train/labels.parquet").set_index("pid").loc[list(ppl["pid"])]
    Y = lab[tnames].to_numpy(float)
    folds = pd.read_csv(f"{WORK}/cache/folds.csv").set_index("pid").loc[list(ppl["pid"]), "fold"].to_numpy()
    ndays = ppl["n_days"].to_numpy()

    def ens(runs):
        Z = []
        for r in runs:
            o = np.load(f"{WORK}/runs/{r}/oof.npz"); s, d = o["scores"], o["done"]
            Z.append((s - s[d].mean(0)) / s[d].std(0))
        return np.mean(Z, 0)

    def metrics(Z, sel):
        m = {}
        for j, t in enumerate(tnames):
            k = sel & np.isfinite(Y[:, j])
            m[t] = S.metric(ttype[t], Y[k, j], Z[k, j]) if k.sum() >= 3 else np.nan
        return m

    def score(Z, sel):
        m = metrics(Z, sel)
        o, d = S.skill(m, ref, dom)
        return 100 * o, {k: 100 * v for k, v in d.items()}, m

    def boot(cands, sel, B=1000, seed=20261209):
        """Participant bootstrap of the skill of several candidates on the same resamples."""
        idx = np.where(sel)[0]; rng = np.random.default_rng(seed)
        out = {k: [] for k in cands}
        for _ in range(B):
            r = rng.choice(idx, len(idx), replace=True)
            for k, Z in cands.items():
                m = {}
                for j, t in enumerate(tnames):
                    q = r[np.isfinite(Y[r, j])]
                    m[t] = S.metric(ttype[t], Y[q, j], Z[q, j]) if len(q) >= 3 else np.nan
                out[k].append(100 * S.skill(m, ref, dom)[0])
        return {k: np.array(v) for k, v in out.items()}

    allf = np.ones(len(ppl), bool); f01 = np.isin(folds, [0, 1])
    FINAL = ["fA_s0", "fB_s0", "fC_s0", "fD_s0", "fE_s0", "fF_s0"]
    out = {"n_train": int(len(ppl)), "n_f01": int(f01.sum()), "n_anchor": int((ndays >= 2).sum()), "n_single": int((ndays == 1).sum())}
    vnd = pd.read_parquet(f"{RAW}/validation/people.parquet", columns=["n_days"])["n_days"].to_numpy()
    man = json.load(open("data/derived/nn_session/info/manifest.json"))
    out["splits"] = {"train": {"n": int(len(ndays)), "days": int(ndays.sum()), "median_days": float(np.median(ndays)),
                               "share_single": float(np.mean(ndays == 1)), "array_bytes": int(man["files"]["train/minutes.f32"]["bytes"])},
                     "validation": {"n": int(len(vnd)), "days": int(vnd.sum()), "median_days": float(np.median(vnd))}}
    assert out["splits"]["train"]["days"] == man["rows"]["train"] and out["splits"]["validation"]["days"] == man["rows"]["validation"]
    # final pipeline, 5-fold cross-validation (encoders pre-trained on all training participants, without labels)
    cands = {"v2": ens(FINAL), "single": ens(["fA_s0"]), "scratch": ens(["s09_K6"]), "v1": ens(["fA_s0", "fA_s1", "fA_s2"])}
    out["cv"] = {}
    B5 = boot(cands, allf)
    for k, Z in cands.items():
        s, d, m = score(Z, allf)
        out["cv"][k] = {"skill": s, "domains": d, "ci": ci(B5[k]), "sd": float(B5[k].std())}
    out["cv"]["v2"]["items"] = {t: float(v) for t, v in score(cands["v2"], allf)[2].items()}
    out["cv"]["diff_single_scratch"] = {"v": out["cv"]["single"]["skill"] - out["cv"]["scratch"]["skill"],
                                        "ci": ci(B5["single"] - B5["scratch"]), "sd": float((B5["single"] - B5["scratch"]).std())}
    out["cv"]["diff_v2_single"] = {"v": out["cv"]["v2"]["skill"] - out["cv"]["single"]["skill"],
                                   "ci": ci(B5["v2"] - B5["single"]), "sd": float((B5["v2"] - B5["single"]).std())}
    # ensemble size: mean over all subsets of k encoders (one fine-tuning run each)
    import itertools
    out["ensemble_size"] = []
    for k in range(1, 7):
        v = [score(ens(list(c)), allf)[0] for c in itertools.combinations(FINAL, k)]
        out["ensemble_size"].append({"k": k, "networks": 5 * k, "mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))})
    # by length of record (out-of-fold scores of the final ensemble)
    out["cv_strata"] = []
    for lab_, lo, hi in BUCKETS:
        sel = (ndays >= lo) & (ndays <= hi)
        m = metrics(cands["v2"], sel)
        out["cv_strata"].append({"bucket": lab_, "n": int(sel.sum()), **{t: float(m[t]) for t in BUCKET_TASKS}})
    # clean protocol: pre-training on folds 2,3,4 only, scored on folds 0 and 1
    AB = {"full": ["s23_ft_ep8", "s30_p01_ep8_seed1"], "pool5": ["ab_pool5_a", "ab_pool5_b"], "pool60": ["ab_pool60_a", "ab_pool60_b"],
          "no_hr": ["ab_nohr_a", "ab_nohr_b"], "no_sleep_workout": ["ab_nosleepwo_a", "ab_nosleepwo_b"],
          "no_phone": ["ab_nophone_a", "ab_nophone_b"], "no_energy": ["ab_noenergy_a", "ab_noenergy_b"],
          "no_watch": ["ab_nowatch_a", "ab_nowatch_b"]}
    cl = {k: ens(v) for k, v in AB.items()}
    cl["scratch"] = ens(["s09_K6"]); cl["scratch2"] = ens(["s01_base", "s05_base_seed1"])
    cl["transformer"] = ens(["t11_p11_lr1e3_a", "t11_p11_lr1e3_b"]); cl["frozen"] = ens(["s22_ft_frozen"])
    cl["single_a"] = ens(["s23_ft_ep8"]); cl["single_b"] = ens(["s30_p01_ep8_seed1"])
    cl["ep15"] = ens(["s19_con_ft_ep15"]); cl["ep30"] = ens(["s15_K6_con_ft"]); cl["ep5"] = ens(["s32_p01_ep5"])
    cl["cls"] = ens(["t7_p08_a", "t7_p08_b"]); cl["anchors1day"] = ens(["t14_p12_a", "t14_p12_b"])
    Bc = boot(cl, f01)
    out["clean"] = {}
    for k, Z in cl.items():
        s, d, m = score(Z, f01)
        out["clean"][k] = {"skill": s, "domains": d, "ci": ci(Bc[k]), "diff_full": s - score(cl["full"], f01)[0],
                           "diff_full_ci": ci(Bc[k] - Bc["full"]),
                           "diff_single": s - score(cl["single_a"], f01)[0], "diff_single_ci": ci(Bc[k] - Bc["single_a"]),
                           "items": {t: float(m[t]) for t in ("BMI_values", "WeightKilograms", "age", "BiologicalSex")}}
    out["clean"]["diff_full_scratch"] = {"v": out["clean"]["full"]["skill"] - out["clean"]["scratch"]["skill"],
                                         "ci": ci(Bc["full"] - Bc["scratch"])}
    out["clean"]["diff_single_scratch"] = {"v": out["clean"]["single_a"]["skill"] - out["clean"]["scratch"]["skill"],
                                           "ci": ci(Bc["single_a"] - Bc["scratch"])}
    # hand-made features + gradient boosting inside the session (diagnostic only)
    dg = json.load(open(f"{WORK}/notes/diag_handfeat_cv.json"))
    out["diag_handfeat"] = dg.get("overall_skill_pct", dg) if isinstance(dg, dict) else dg
    return out


# ------------------------------------------------------------------------------------------------ energy channel
def energy_analysis():
    """POST HOC. Body-size tasks for participants with and without any day of watch active-energy data.

    Availability comes from data/derived/minute_day_features_full.parquet (one row per eligible day; kcal is NaN when
    the day's energy channel is empty). Test: all methods, frozen predictions. Training: out-of-fold scores of the
    final ensemble (a check of the figures the model wrote in its notebook). Aggregates only."""
    d = pd.read_parquet("data/derived/minute_day_features_full.parquet", columns=["user_id", "kcal", "hr_minutes", "steps_watch"])
    d["user_id"] = d["user_id"].astype(str)
    has = (d["kcal"] > 0).groupby(d["user_id"]).any()
    # any other watch signal (heart rate or watch steps) on any day: tells "no energy data" from "no watch at all"
    other = ((d["hr_minutes"] > 0) | (d["steps_watch"] > 0)).groupby(d["user_id"]).any()
    tasks = ["WeightKilograms", "BMI_values", "BMI_categories", "age"]
    meths = ["linear", "xgboost", "lsm2", OURS]
    rng = np.random.default_rng(20261210)
    out = {"share_with_energy_all": float(has.mean())}
    # ---- test
    pub = load_published()
    P = pd.read_csv(f"{RUN}/test/pred_test.csv", index_col=0)
    ix = pd.read_csv("data/derived/requests_zs_v0.2_full/test_index.csv")
    uid = dict(zip(ix["custom_id"], ix["user_id"].astype(str)))
    P.index = [uid[c] for c in P.index]
    out["test_n"] = int(len(P)); out["test_with_energy"] = int(has.reindex(P.index).fillna(False).sum())
    he = has.reindex(P.index).fillna(False).to_numpy(bool); ho = other.reindex(P.index).fillna(False).to_numpy(bool)
    out["test_without_energy"] = int((~he).sum()); out["test_without_energy_no_watch"] = int((~he & ~ho).sum())
    rows = []
    for t in tasks:
        g = pub[t].copy(); g[OURS] = P.reindex(g.index)[t].to_numpy(float)
        ty = str(g["task_type"].iloc[0]); e = has.reindex(g.index).fillna(False).to_numpy(bool)
        y = g["y"].to_numpy(float)
        for lab, sel in (("with", e), ("without", ~e)):
            idx = np.where(sel)[0]
            r = {"task": t, "stratum": lab, "n": int(len(idx))}
            bs = {m: [] for m in meths}
            for _ in range(1000):
                q = rng.choice(idx, len(idx), replace=True)
                for m in meths:
                    bs[m].append(metric(ty, y[q], g[m].to_numpy(float)[q]))
            for m in meths:
                r[m] = {"v": float(metric(ty, y[idx], g[m].to_numpy(float)[idx])), "ci": ci(np.array(bs[m]))}
            rows.append(r)
    out["test"] = rows
    # ---- training participants, out-of-fold scores of the final ensemble
    sheet = pd.read_csv("data/derived/nn_session/info/task_sheet.csv")
    tnames = list(sheet["task"]); ttype = dict(zip(sheet["task"], sheet["type"]))
    ppl = pd.read_parquet(f"{RAW}/train/people.parquet")
    lab = pd.read_parquet(f"{RAW}/train/labels.parquet").set_index("pid").loc[list(ppl["pid"])]
    from scipy.stats import spearmanr
    ka = np.isfinite(lab["age"].to_numpy(float))
    out["train_ndays_age_rho"] = float(spearmanr(ppl["n_days"].to_numpy()[ka], lab["age"].to_numpy(float)[ka])[0])
    ixt = pd.read_csv("data/derived/labeltrained/train_index.csv") if os.path.exists("data/derived/labeltrained/train_index.csv") else None
    if ixt is not None:
        uidt = dict(zip(ixt["custom_id"], ixt["user_id"].astype(str)))
        e = np.array([bool(has.get(uidt.get(p), False)) for p in ppl["pid"]])
        Z = []
        for r_ in ["fA_s0", "fB_s0", "fC_s0", "fD_s0", "fE_s0", "fF_s0"]:
            o = np.load(f"{WORK}/runs/{r_}/oof.npz"); sc, dn = o["scores"], o["done"]
            Z.append((sc - sc[dn].mean(0)) / sc[dn].std(0))
        Z = np.mean(Z, 0)
        out["train_n"] = int(len(ppl)); out["train_with_energy"] = int(e.sum()); tr = []
        for t in tasks:
            j = tnames.index(t); yy = lab[t].to_numpy(float)
            for lab_, sel in (("with", e), ("without", ~e)):
                k = sel & np.isfinite(yy)
                tr.append({"task": t, "stratum": lab_, "n": int(k.sum()), "v": float(metric(ttype[t], yy[k], Z[k, j]))})
        out["train"] = tr
    return out


# ------------------------------------------------------------------------------------------------ session record
def session_analysis():
    st = json.load(open(f"{RUN}/state.json")); se = json.load(open(f"{RUN}/session.json"))
    recs = [json.loads(l) for l in open(f"{RUN}/transcript.jsonl")]
    A = [r for r in recs if r["kind"] == "assistant"]; T = [r for r in recs if r["kind"] == "tool_result"]
    u = collections.Counter()
    for r in A:
        us = r["usage"]
        u["input"] += us["input_tokens"]; u["output"] += us["output_tokens"]
        u["cache_read"] += us["cache_read_input_tokens"]; u["cache_write"] += us["cache_creation_input_tokens"]
        u["thinking"] += (us.get("output_tokens_details") or {}).get("thinking_tokens", 0)
    t0 = ts(se["started"]); t1 = ts(recs[-1]["time"])
    jobs = st["jobs"]; gj = [j for j in jobs.values() if j["gpu"]]
    runs = pd.read_csv(f"{WORK}/runs.csv")
    # Python files the LLM wrote: its source folder and the deliverable; a file copied unchanged counts once
    py = {}
    for p in sorted(glob.glob(f"{WORK}/src/*.py")) + sorted(glob.glob(f"{WORK}/final/**/*.py", recursive=True)):
        py.setdefault(hashlib.sha256(open(p, "rb").read()).hexdigest(), p)
    # the delivered networks, the runs that trained them and the settings of those runs
    fm = json.load(open(f"{RUN}/frozen_final/models.json"))
    ft_runs = list(fm["runs"])
    cfg = {r: json.load(open(f"{WORK}/runs/{r}/config.json")) for r in ft_runs}
    enc_runs = [cfg[r]["init"].split("/")[-2] for r in ft_runs]
    cfg.update({r: json.load(open(f"{WORK}/runs/{r}/config.json")) for r in enc_runs})
    gh = runs.set_index("run")["gpu_h"].astype(float)
    brief = open(se["system_prompt_file"], encoding="utf-8").read()
    out = {"model": se["model"], "effort": se["effort"], "started": se["started"], "ended": recs[-1]["time"],
           "wall_hours": (t1 - t0) / 3600, "turns": st["turns"], "tool_calls": st["tool_calls"], "usd": st["usd"],
           "gpu_hours": st["gpu_seconds"] / 3600, "chapters": st["chapter"], "tokens": dict(u),
           "tools": dict(collections.Counter(r["tool"] for r in T)),
           "result_chars": PC.get("result_chars_original", sum(len(r["result"]) for r in T)),
           "jobs": len(jobs), "gpu_jobs": len(gj), "gpu_job_hours": sum(j["seconds"] for j in gj) / 3600,
           "n_runs": int(len(runs)), "n_sup_runs": int(runs["script"].str.startswith("train_sup").sum()),
           "n_pre_runs": int(runs["script"].str.startswith("pretrain").sum()),
           "runs_gpu_hours": float(pd.to_numeric(runs["gpu_h"], errors="coerce").sum()),
           "n_run_folders": len([d for d in os.listdir(f"{WORK}/runs") if os.path.isdir(f"{WORK}/runs/{d}") and not d.startswith("_")]),
           "n_pre_folders": len([d for d in os.listdir(f"{WORK}/runs") if os.path.isdir(f"{WORK}/runs/{d}") and d.startswith("p")]),
           "py_files": len(py), "py_lines": sum(sum(1 for _ in open(p)) for p in py.values()),
           "limits": se["limits"], "prices": se["prices_usd_per_mtok"], "max_tokens": se["max_tokens"],
           "brief_usd": int(re.search(r"API: US\$(\d+)", brief).group(1)),
           "final": {"n_networks": len(fm["models"]), "ft_runs": ft_runs, "enc_runs": enc_runs,
                     "gpu_hours": float(gh.loc[ft_runs + enc_runs].sum()), "enc_gpu_hours": [float(gh[r]) for r in enc_runs],
                     "config": {r: cfg[r] for r in ft_runs[:1] + enc_runs[:1]},
                     "enc_seeds": [cfg[r]["seed"] for r in enc_runs], "ft_seeds": [cfg[r]["seed"] for r in ft_runs]},
           "clean_pre_steps": json.load(open(f"{WORK}/runs/p01_con_f234/config.json"))["steps"]}
    # time line of runs: finish time (file time of the run's result) in hours since the start of the session
    tl = []
    for _, r in runs.iterrows():
        d = f"{WORK}/runs/{r['run']}"
        if PC:   # public copy: weights and predictions are not there, so the build script recorded the finish times
            if r["run"] not in PC["run_finish_times"]:
                continue
        else:
            f = next((p for p in (f"{d}/cv.json", f"{d}/oof.npz", f"{d}/enc.pt", f"{d}/log.txt") if os.path.exists(p)), None)
            if f is None:
                continue
        kind = ("pretrain" if str(r["script"]).startswith("pretrain") else
                "cv5_scratch" if (str(r["folds"]) == "0,1,2,3,4" and r["script"] == "train_sup.py") else
                "cv5_pretrained" if str(r["folds"]) == "0,1,2,3,4" else "clean")
        tf = PC["run_finish_times"][r["run"]] if PC else os.path.getmtime(f)
        tl.append({"run": r["run"], "h": (tf - t0) / 3600, "kind": kind,
                   "skill": None if pd.isna(r["cv_skill"]) else float(r["cv_skill"]), "gpu_h": float(r["gpu_h"])})
    out["timeline"] = tl
    out["job_spans"] = [{"name": k, "gpu": j["gpu"], "h0": (j["start"] - t0) / 3600, "h1": (j["end"] - t0) / 3600} for k, j in jobs.items()]
    acc = [json.load(open(p)) for p in sorted(glob.glob(f"{RUN}/acceptance_[0-9][0-9].json"))]
    out["checks"] = [{"h": (ts(a["time"]) - t0) / 3600,
                      "skill": a["score"]["overall_skill_pct"], "final": a["final_call"]} for a in acc]
    # cumulative cost and GPU time by turn
    out["cost_curve"] = [{"h": (ts(r["time"]) - t0) / 3600, "usd": float(np.sum([x["usd"] for x in A[:i + 1]]))}
                         for i, r in enumerate(A)]
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    parts = {"test": test_analysis, "validation": validation_analysis, "development": development_analysis, "session": session_analysis,
             "energy": energy_analysis}
    res = {}
    for k, fn in parts.items():
        pf = f"{OUT}/part_{k}.json"
        if only is None or k in only or not os.path.exists(pf):
            t0 = time.time(); json.dump(fn(), open(pf, "w"), indent=1); print(f"part {k}: {time.time() - t0:.0f} s")
        res[k] = json.load(open(pf))
    json.dump(res, open(f"{OUT}/numbers.json", "w"), indent=1)
    t = res["test"]; m = t["methods"]
    print("TEST skill:", {n: round(m[n]["skill"], 1) for n in NAMES})
    print("ours CI", [round(x, 1) for x in m[OURS]["skill_ci"]], "| diff vs LSM-2", round(m["lsm2"]["diff"], 1), [round(x, 1) for x in m["lsm2"]["diff_ci"]])
    print("avg rank:", {n: round(m[n]["avg_rank"], 2) for n in NAMES})
    print("best on", t["n_best"], "| above LSM-2 on", t["n_above_lsm2"], "(CI excludes 0:", t["n_sig_above_lsm2"], "above,", t["n_sig_below_lsm2"], "below)")
    print("vs best published: CI excludes 0 on", t["n_sig_above_best"], "above,", t["n_sig_below_best"], "below")
    print("vs linear:", t["n_above_linear"], "above;", t["n_sig_above_linear"], "sig above,", t["n_sig_below_linear"], "sig below")
    for k, v in t["sensitivity"].items():
        print("sens", k, {n: round(v[n]["skill"], 1) for n in ("lsm2", "xgboost", OURS)}, "diff LSM-2", round(v["lsm2"]["diff"], 1), [round(x, 1) for x in v["lsm2"]["diff_ci"]])
    for s in t["strata"]:
        print("stratum", s["bucket"], "n", s["n"], "tasks", s["n_tasks_in_skill"], {n: round(v, 1) for n, v in s["skill"].items()},
              {tt: (s["items"][tt]["n"], round(s["items"][tt][OURS]["v"], 3), round(s["items"][tt]["lsm2"]["v"], 3)) for tt in BUCKET_TASKS})
    d = res["development"]
    print("CV:", {k: (round(v["skill"], 2), [round(x, 1) for x in v["ci"]]) for k, v in d["cv"].items() if isinstance(v, dict) and "skill" in v})
    print("CV diffs:", d["cv"]["diff_single_scratch"], d["cv"]["diff_v2_single"])
    print("ensemble size:", [(e["networks"], round(e["mean"], 2)) for e in d["ensemble_size"]])
    for k, v in d["clean"].items():
        if "skill" in v:
            print(f"clean {k:18s} {v['skill']:+6.2f} diff {v['diff_full']:+6.2f} {[round(x, 1) for x in v['diff_full_ci']]} items {({a: round(b, 3) for a, b in v['items'].items()})} dom {({a[:4]: round(b, 1) for a, b in v['domains'].items()})}")
    print("clean diffs:", d["clean"]["diff_full_scratch"], d["clean"]["diff_single_scratch"])
    s = res["session"]
    print("session:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if k not in ("timeline", "job_spans", "cost_curve", "limits", "prices")})
