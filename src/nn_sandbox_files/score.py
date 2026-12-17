#!/usr/bin/env python3
"""Official-style scoring of a predictions table on the VALIDATION participants.

Usage (inside the sandbox):
    python /data/info/score.py PREDICTIONS.csv [--json OUT.json] [--quiet]
or from Python:
    import sys; sys.path.insert(0, "/data/info"); from score import score_table
    result = score_table(pred_df)            # pred_df: index = pid, one column per item

PREDICTIONS.csv: first column pid, then one column per item, named exactly as in /data/info/task_sheet.csv (column
"task"). Every pid of /data/validation/people.parquet must have a finite number for every item.

Scoring rules (the benchmark's):
  - an item is scored on the validation participants who have a label for it (its cohort) and have sensor days;
  - binary items: average precision (area under the precision-recall curve);
    ordinal items: Spearman correlation between the prediction and the label code as stored;
    regression items: Pearson correlation between the prediction and the label;
  - skill against the reference (a linear model on hourly summaries that also uses age, sex and BMI where allowed):
    ratio = clip((1 - metric) / (1 - reference metric), 0.01, 100) per item; domain skill = 1 - geometric mean of the
    ratios of the domain's items; overall skill = mean of the five domain skills.
Prints aggregates only.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score

INFO = "/data/info"
VALIDATION = "/data/validation"


def metric(ttype, y, p):
    if ttype == "binary":
        return float(average_precision_score(y.astype(int), p)) if len(np.unique(y)) > 1 else float("nan")
    if np.std(p) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(y, p)[0] if ttype == "ordinal" else pearsonr(y, p)[0])


def skill(m_model, m_ref, domain_of):
    domains = list(dict.fromkeys(domain_of.values()))
    dom = {}
    for d in domains:
        r = [np.clip((1 - m_model[t]) / (1 - m_ref[t]), 0.01, 100) for t in domain_of
             if domain_of[t] == d and np.isfinite(m_model.get(t, np.nan)) and np.isfinite(m_ref.get(t, np.nan))]
        dom[d] = 1 - float(np.exp(np.mean(np.log(r)))) if r else float("nan")
    return float(np.nanmean(list(dom.values()))), dom


def score_table(pred, labels=None, sheet=None, people=None):
    """pred: DataFrame indexed by pid with one column per item. Returns a dict with per-item metrics and skill."""
    sheet = pd.read_csv(f"{INFO}/task_sheet.csv") if sheet is None else sheet
    labels = pd.read_parquet(f"{VALIDATION}/labels.parquet") if labels is None else labels
    people = pd.read_parquet(f"{VALIDATION}/people.parquet") if people is None else people
    labels = labels.set_index("pid")
    have = set(people["pid"])
    missing_people = sorted(have - set(pred.index))
    if missing_people:
        raise ValueError(f"{len(missing_people)} validation participants with sensor days have no prediction row")
    rows, m, ref, domain_of = [], {}, {}, {}
    for _, s in sheet.iterrows():
        t = s["task"]
        if t not in pred.columns:
            raise ValueError(f"no prediction column for item {t!r}")
        cohort = [p for p in labels.index[labels[t].notna()] if p in have]
        y = labels.loc[cohort, t].to_numpy(float)
        p = pred.loc[cohort, t].to_numpy(float)
        if not np.isfinite(p).all():
            raise ValueError(f"item {t!r}: {int((~np.isfinite(p)).sum())} predictions are not finite numbers")
        m[t], ref[t], domain_of[t] = metric(s["type"], y, p), float(s["linear_validation_metric"]), s["domain"]
        rows.append({"task": t, "domain": s["domain"], "type": s["type"], "metric_name": s["metric"], "n": len(cohort),
                     "metric": round(m[t], 4), "reference": ref[t]})
    overall, dom = skill(m, ref, domain_of)
    return {"overall_skill_pct": round(100 * overall, 2), "domain_skill_pct": {d: round(100 * v, 2) for d, v in dom.items()},
            "items": rows}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 and not (len(args) == 2 and "--json" in sys.argv):
        sys.exit(__doc__)
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    path = [a for a in args if a != out_json][0]
    P = pd.read_csv(path, index_col=0)
    P.index = P.index.astype(str)
    res = score_table(P)
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)
    if "--quiet" not in sys.argv:
        pd.set_option("display.width", 200)
        print(pd.DataFrame(res["items"]).to_string(index=False))
    print(f"\nvalidation skill against the reference: {res['overall_skill_pct']:+.2f}%; by domain: " +
          ", ".join(f"{d} {v:+.2f}" for d, v in res["domain_skill_pct"].items()))
