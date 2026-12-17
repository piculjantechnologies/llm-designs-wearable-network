"""Scoring helpers of the test evaluation, gathered in one module for this repository.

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
TAB = pd.read_csv("results/openmhc_paper_table27.csv")


DOMAIN = dict(zip(TAB["task"], TAB["domain"]))


DOMAINS = list(dict.fromkeys(TAB["domain"]))


def metric(ttype, y, p):
    if ttype == "binary":
        return average_precision_score(y.astype(int), p) if len(np.unique(y)) > 1 else np.nan
    if np.std(p) == 0 or np.std(y) == 0:
        return np.nan
    return spearmanr(y, p)[0] if ttype == "ordinal" else pearsonr(y, p)[0]


def skill(m_model, m_ref):
    """m_*: {task: metric}. Returns (aggregate S, {domain: S}) as fractions."""
    dom = {}
    for d in DOMAINS:
        r = [np.clip((1 - m_model[t]) / (1 - m_ref[t]), 0.01, 100) for t in DOMAIN if DOMAIN[t] == d
             and np.isfinite(m_model.get(t, np.nan)) and np.isfinite(m_ref.get(t, np.nan))]
        dom[d] = 1 - float(np.exp(np.mean(np.log(r)))) if r else np.nan
    return float(np.nanmean(list(dom.values()))), dom

# ---- from build_prompts.py: the 32 tasks as (output key, benchmark task, type, description, bands as (key, label,
#      benchmark code)); the output keys and the bands are not used here
FEEL = "the 0-10 answer grouped into four bands from low to very high"


WB_BANDS = [("low", "low", 3), ("medium", "medium", 2), ("high", "high", 1), ("very_high", "very high", 0)]


TASKS = [
    ("age_years", "age", "regression", "Age in years.", None),
    ("p_male", "BiologicalSex", "binary", "Probability that the person's sex is male (rather than female).", None),
    ("p_diabetes", "Diabetes", "binary", "Probability that the person reported having diabetes.", None),
    ("p_hypertension", "Hypertension", "binary", "Probability that the person reported having high blood pressure (hypertension).", None),
    ("p_any_heart_disease", "cardiovascular_disease", "binary", "Probability that the person reported any heart disease from the study's list (for example coronary artery disease, heart attack, heart failure, atrial fibrillation, congenital heart defect, pulmonary hypertension).", None),
    ("p_heart_failure", "Heart Failure or CHF", "binary", "Probability that the person reported heart failure or congestive heart failure.", None),
    ("p_atrial_fibrillation", "Atrial fibrillation (Afib)", "binary", "Probability that the person reported atrial fibrillation.", None),
    ("p_pulmonary_hypertension", "PH", "binary", "Probability that the person reported pulmonary hypertension.", None),
    ("p_coronary_artery_disease", "CAD", "binary", "Probability that the person reported coronary artery disease (coronary blockage or stenosis).", None),
    ("p_congenital_heart_defect", "Congenital Heart", "binary", "Probability that the person reported a congenital heart defect.", None),
    ("p_peripheral_vascular_disease", "Peripheral/Systemic Vascular Disease", "binary", "Probability that the person reported peripheral or systemic vascular disease.", None),
    ("p_stroke_or_tia", "Cerebrovascular Disease", "binary", "Probability that the person reported a stroke or transient ischaemic attack (cerebrovascular disease).", None),
    ("framingham_10y_risk", "framingham_risk", "regression", "10-year risk of hard atherosclerotic cardiovascular disease from the Framingham equation, computed from the person's questionnaire answers, as a fraction between 0 and 1.", None),
    ("p_sleep_disorder_diagnosis", "sleep_diagnosis1", "binary", "Probability that the person answered yes to: 'Have you ever been told by a doctor or other health professional that you have a sleep disorder?'", None),
    ("bmi", "BMI_values", "regression", "Body mass index in kg/m2.", None),
    ("bmi_band", "BMI_categories", "ordinal", "Body mass index band.",
     [("underweight", "underweight (below 19.9)", 0), ("normal", "normal (19.9 to 24.9)", 1),
      ("overweight", "overweight (24.9 to 29.9)", 2), ("obesity", "obesity (29.9 to 39.9)", 3),
      ("morbid_obesity", "morbid obesity (39.9 or more)", 4)]),
    ("weight_kg", "WeightKilograms", "regression", "Body weight in kilograms.", None),
    ("systolic_bp_mmhg", "SystolicBloodPressure", "regression", "Self-reported systolic blood pressure in mmHg.", None),
    ("bp_band", "blood_pressure_categories", "ordinal", "Blood pressure category from the person's self-reported systolic and diastolic values (American Heart Association categories).",
     [("normal", "normal", 0), ("elevated", "elevated", 1), ("stage1", "hypertension stage 1", 2),
      ("stage2", "hypertension stage 2", 3), ("crisis", "hypertensive crisis", 4)]),
    ("hdl_mmol_l", "Hdl", "regression", "Self-reported HDL cholesterol in mmol/L.", None),
    ("ldl_mmol_l", "Ldl", "regression", "Self-reported LDL cholesterol in mmol/L.", None),
    ("total_cholesterol_mmol_l", "TotalCholesterol", "regression", "Self-reported total cholesterol in mmol/L.", None),
    ("life_satisfaction", "satisfiedwith_life", "ordinal", f"Answer to 'Overall, how satisfied are you with life as a whole these days?' (0 = not at all, 10 = completely), {FEEL}.", WB_BANDS),
    ("life_worthwhile", "feel_worthwhile1", "ordinal", f"Answer to 'Overall, to what extent do you feel the things you do in your life are worthwhile?' (0 = not at all, 10 = completely), {FEEL}.", WB_BANDS),
    ("happy_yesterday", "feel_worthwhile2", "ordinal", f"How happy the person felt yesterday (0 = not at all, 10 = all of the time), {FEEL}.", WB_BANDS),
    ("worried_yesterday", "feel_worthwhile3", "ordinal", f"How worried the person felt yesterday (0 = not at all, 10 = all of the time), {FEEL}.", WB_BANDS),
    ("depressed_yesterday", "feel_worthwhile4", "ordinal", f"How depressed the person felt yesterday (0 = not at all, 10 = all of the time), {FEEL}.", WB_BANDS),
    ("p_regular_work", "work", "binary", "Probability that the person answered yes to 'Do you do regular work?'", None),
    ("vigorous_minutes_per_week", "vigorous_act", "regression", "Answer to 'Overall, how many minutes of vigorous activity do you get in a week?' (minutes per week).", None),
    ("usual_sleep_duration", "sleep_time_categories", "ordinal", "Usual hours of sleep per night as reported by the person.",
     [("six_or_less", "6 hours or less", 3), ("seven", "7 hours", 1), ("eight_to_nine", "8 to 9 hours", 0),
      ("ten_or_more", "10 hours or more", 2)]),
    ("usual_wake_time", "WakeUpTime_categories", "ordinal", "Usual wake-up time as entered by the person.",
     [("before_0500", "before 05:00", 1), ("0500_to_0700", "05:00 to 07:00", 0), ("0700_to_0900", "07:00 to 09:00", 2),
      ("after_0900", "09:00 or later", 3)]),
    ("usual_bedtime", "GoSleepTime_categories", "ordinal", "Usual bedtime as entered by the person.",
     [("1900_to_2100", "19:00 to 21:00", 1), ("2100_to_2300", "21:00 to 23:00", 0), ("2300_to_0100", "23:00 to 01:00", 2),
      ("0100_to_0700", "01:00 to 07:00", 3), ("0700_to_1900", "07:00 to 19:00 (daytime sleeper)", 4)]),
]

# ---- from combine_test.py: the per-person test predictions that the benchmark publishes for its eight methods
LB = os.path.join("data", "openmhc_leaderboard", "downstream")


METHODS = ["linear", "multirocket", "xgboost", "gru_d", "lsm2", "wbm", "toto", "chronos2"]


PAPER_NAME = {"linear": "Linear", "multirocket": "MultiRocket", "xgboost": "XGBoost", "gru_d": "GRU-D", "lsm2": "LSM-2",
              "wbm": "WBM", "toto": "Toto", "chronos2": "Chronos-2"}


def load_published():
    """{task: DataFrame indexed by user_id with y_true, ttype and one prediction column per method}."""
    frames = []
    for m in METHODS:
        d = pd.read_parquet(os.path.join(LB, f"{m}.parquet"))
        d = d[(d["subgroup_attr"] == "all") & (d["subgroup_value"] == "all")]
        d = d.assign(user_id=d["user_id"].astype(str), task=d["task"].astype(str), task_type=d["task_type"].astype(str))
        d["pred"] = np.where(d["task_type"] == "binary", d["y_proba"], d["y_pred"]).astype(float)
        frames.append(d[["task", "task_type", "user_id", "y_true", "pred"]].rename(columns={"pred": m, "y_true": f"y_{m}"}))
    out = {}
    base = frames[0]
    for f, m in zip(frames[1:], METHODS[1:]):
        base = base.merge(f.drop(columns="task_type"), on=["task", "user_id"], how="outer")
    for t, g in base.groupby("task", sort=False):
        g = g.set_index("user_id")
        ys = g[[f"y_{m}" for m in METHODS]].to_numpy(float)
        if np.isnan(ys).any() or not np.allclose(ys, ys[:, :1]):
            sys.exit(f"{t}: methods disagree on cohort or labels")
        g["y"] = ys[:, 0]
        out[t] = g.drop(columns=[f"y_{m}" for m in METHODS])
    return out
