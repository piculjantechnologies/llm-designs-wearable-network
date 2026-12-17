#!/usr/bin/env python3
"""Charts of the manuscript, drawn from paper/generated/numbers.json (aggregates only; no participant data is read).

Run from the apple_llm folder after make_numbers.py, with a Python that has matplotlib:
    python -I paper/analysis/figures.py
Writes paper/figures/fig_timeline.pdf, fig_tasks.pdf, fig_robust.pdf (and .png previews).

Colour: three categorical hues in a fixed order, checked with the palette validator (all pairs: colour-vision-deficiency
separation 12.6, normal-vision 23.0); every series also has its own marker shape and a text label, and all values are
in the tables. Text is always in the text ink, never in a series colour.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("paper/generated/numbers.json"))
T, D, S = R["test"], R["development"], R["session"]
OURS = "fable_nn"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # this work, LSM-2, third series
INK, INK2, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.6,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(f"paper/figures/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"paper/figures/{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Figure: the session over time
def fig_timeline():
    fig, (ax, ag) = plt.subplots(2, 1, figsize=(7.0, 3.7), sharex=True, gridspec_kw={"height_ratios": [5.2, 0.55], "hspace": 0.08})
    tl = [r for r in S["timeline"] if r["skill"] is not None]
    kinds = [("cv5_scratch", "o", AQUA, "From scratch; 5-fold cross-validation", False),
             ("clean", "s", ORANGE, "Pre-trained on folds 2–4; scored on held-out folds 0–1", False),
             ("clean_abl", "s", ORANGE, "  same protocol, input channels or resolution removed", True),
             ("cv5_pretrained", "D", BLUE, "Final pipeline (encoder pre-trained on all folds); 5-fold cross-validation", False)]
    SCR01 = "s44_scratch_con1_ep30"          # the one from-scratch run that was scored on folds 0-1
    for k, mk, col, lab, hollow in kinds:
        pts = [r for r in tl if r["run"] != SCR01 and ((r["kind"] == k and not r["run"].startswith("ab_")) or
                                                        (k == "clean_abl" and r["run"].startswith("ab_")))]
        ax.scatter([r["h"] for r in pts], [r["skill"] for r in pts], s=17, marker=mk, facecolor="white" if hollow else col,
                   edgecolor=col if hollow else "white", linewidth=0.9 if hollow else 0.5, label=lab, zorder=3)
    r44 = [r for r in tl if r["run"] == SCR01][0]
    ax.scatter([r44["h"]], [r44["skill"]], s=17, marker="o", facecolor="white", edgecolor=AQUA, linewidth=0.9, zorder=3)
    ax.annotate("from scratch, auxiliary loss,\nscored on folds 0–1", (r44["h"], r44["skill"]), xytext=(5, -4), textcoords="offset points", fontsize=6.5,
                color=INK2, ha="left", va="center", linespacing=1.15)
    ck = S["checks"]
    ax.scatter([c["h"] for c in ck], [c["skill"] for c in ck], s=70, marker="*", facecolor=INK, edgecolor="white", linewidth=0.5,
               label="Complete deliverable scored on the validation split (acceptance check)", zorder=4)
    for c in ck[:3]:
        ax.annotate(f"{c['skill']:+.1f}", (c["h"], c["skill"]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
    m = T["methods"][OURS]
    xt = S["wall_hours"] + 1.35
    ax.errorbar([xt], [m["skill"]], yerr=[[m["skill"] - m["skill_ci"][0]], [m["skill_ci"][1] - m["skill"]]], fmt="D", ms=5.5,
                color=INK, mfc="white", mec=INK, mew=1.1, elinewidth=1.0, capsize=2, zorder=4, label="Single run on the test split (after the session; 95% CI)")
    ax.annotate(f"{m['skill']:+.1f}", (xt, m["skill_ci"][1]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    ax.axvline(S["wall_hours"], color="#8c8c8c", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(S["wall_hours"] - 0.15, 30.3, "session ends", ha="right", va="bottom", fontsize=6.5, color=INK2)
    lsm = T["methods"]["lsm2"]["skill"]
    ax.axhline(lsm, color="#8c8c8c", lw=0.6, ls=(0, (1, 2)), zorder=1)
    ax.text(14.3, lsm + 0.3, f"LSM-2 on the test split ({lsm:+.1f})", fontsize=6.5, color=INK2, va="bottom")
    for x, y, s in ((1.0, 9.6, "explicit clock-time read-out:\nworse, dropped"), (4.7, 25.3, "label-free pre-training,\nthen short fine-tuning"),
                    (14.6, 28.0, "six encoders × five folds"), (19.4, 6.5, "input ablations")):
        ax.text(x, y, s, fontsize=6.5, color=INK2, ha="left", va="center", linespacing=1.15)
    ax.set_ylim(0, 31.5); ax.set_xlim(-0.4, xt + 0.9)
    ax.set_ylabel("Skill vs. linear reference (%)")
    clean(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=1, fontsize=6.6, handletextpad=0.4, borderaxespad=0, labelspacing=0.25)
    for j in S["job_spans"]:
        if j["gpu"]:
            ag.broken_barh([(j["h0"], j["h1"] - j["h0"])], (0.15, 0.7), facecolor="#b9c4d0", edgecolor="white", linewidth=0.8)
    ag.set_ylim(0, 1); ag.set_yticks([]); clean(ag, grid=None); ag.spines["left"].set_visible(False)
    ag.text(-0.55, 0.5, "GPU jobs", ha="right", va="center", fontsize=6.8, color=INK2)
    ag.set_xlabel("Hours since the start of the session")
    ag.set_xticks(list(range(0, 25, 4)))
    save(fig, "fig_timeline")


# ------------------------------------------------------------------ Figure: every task on the test split
def fig_tasks():
    doms = ["Demographics", "Medical conditions & risk", "Vitals & blood biomarkers", "Mental well-being", "Sleep & lifestyle"]
    rows, y, yt, ylab, dom_y = [], 0.0, [], [], []
    for d in doms:
        rs = sorted([r for r in T["tasks"] if r["domain"] == d], key=lambda r: -r["tskill"][OURS])
        dom_y.append((y - 0.15, d)); y += 0.95
        for r in rs:
            rows.append((y, r)); yt.append(y); ylab.append(r["name"]); y += 1
        y += 0.35
    XLIM = (-45, 90)
    fig = plt.figure(figsize=(7.0, 6.9))
    ax = fig.add_axes([0.235, 0.065, 0.475, 0.88])
    ax.axvline(0, color="#8c8c8c", lw=0.7, zorder=1)
    for yy, r in rows:
        lo, hi = r["tskill_ci"][OURS]
        vals = [lo, hi] + [r["tskill"][k] for k in (OURS, "lsm2", "xgboost")]
        assert XLIM[0] < min(vals) and max(vals) < XLIM[1], (r["name"], vals)     # nothing is drawn outside the axis
        ax.plot([lo, hi], [yy, yy], color=BLUE, lw=1.1, solid_capstyle="round", zorder=2, alpha=0.55)
        ax.scatter([r["tskill"]["xgboost"]], [yy], s=15, marker="^", facecolor="white", edgecolor=AQUA, linewidth=1.0, zorder=3)
        ax.scatter([r["tskill"]["lsm2"]], [yy], s=17, marker="s", facecolor="white", edgecolor=ORANGE, linewidth=1.0, zorder=4)
        ax.scatter([r["tskill"][OURS]], [yy], s=22, marker="o", facecolor=BLUE, edgecolor="white", linewidth=0.6, zorder=5)
    ax.set_yticks(yt); ax.set_yticklabels(ylab, fontsize=6.9, color=INK); ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.6, -0.9); ax.set_xlim(*XLIM)
    for yy, d in dom_y:
        ax.text(-0.485, yy, d, transform=ax.get_yaxis_transform(), fontsize=7.1, fontweight="bold", ha="left", va="center", color=INK)
    ax.set_xlabel("Reduction of error relative to the linear reference (%)   → better")
    clean(ax, grid="x")
    hs = [plt.Line2D([], [], marker="o", ls="-", lw=1.1, color=BLUE, ms=5, mfc=BLUE, mec="white", label="This work (line: 95% CI)"),
          plt.Line2D([], [], marker="s", ls="", ms=4.3, mfc="white", mec=ORANGE, mew=1.0, label="LSM-2"),
          plt.Line2D([], [], marker="^", ls="", ms=4.3, mfc="white", mec=AQUA, mew=1.0, label="XGBoost")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=6.9, handletextpad=0.3, borderaxespad=0.2,
              columnspacing=1.4)
    # value columns: the metric itself
    cols = [("This work", OURS), ("LSM-2", "lsm2"), ("Linear", "linear")]
    x0 = 1.035
    for k, (lab, key) in enumerate(cols):
        ax.text(x0 + 0.135 * k + 0.115, -0.2, lab, transform=ax.get_yaxis_transform(), fontsize=6.7, ha="right", va="center", color=INK2)
        for yy, r in rows:
            best = max(r["metrics"], key=r["metrics"].get) == key
            ax.text(x0 + 0.135 * k + 0.115, yy, f"{r['metrics'][key]:.3f}".replace("-", "−"), transform=ax.get_yaxis_transform(), fontsize=6.7,
                    ha="right", va="center", color=INK, fontweight="bold" if best else "normal")
    ax.text(x0 + 0.47, -0.2, "Metric", transform=ax.get_yaxis_transform(), fontsize=6.7, ha="left", va="center", color=INK2)
    short = {"AUPRC": "AUPRC", "Spearman": "ρ", "Pearson": "r"}
    for yy, r in rows:
        ax.text(x0 + 0.47, yy, short[r["metric_name"]], transform=ax.get_yaxis_transform(), fontsize=6.7, ha="left", va="center", color=INK2)
    save(fig, "fig_tasks")


# ------------------------------------------------------------------ Figure: what the result depends on
def fig_robust():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw={"wspace": 0.36, "width_ratios": [1.05, 1, 1]})
    ax = axs[0]
    es = D["ensemble_size"]
    # in cross-validation a participant is scored by one network per encoder (the one whose fold left them out), so
    # the x axis counts encoders, not the 5 * k networks that an ensemble of k encoders holds
    x = [e["k"] for e in es]
    ax.vlines(x, [e["min"] for e in es], [e["max"] for e in es], color=BLUE, lw=1.0, alpha=0.55, zorder=2)
    ax.plot(x, [e["mean"] for e in es], color=BLUE, lw=1.4, marker="o", ms=4.2, mec="white", mew=0.6, zorder=3)
    sc = D["cv"]["scratch"]["skill"]
    ax.axhline(sc, color="#8c8c8c", lw=0.7, ls=(0, (3, 2)))
    ax.text(x[-1], sc + 0.25, "trained from scratch", fontsize=6.4, color=INK2, ha="right", va="bottom")
    ax.set_xticks(x); ax.set_ylim(14.5, 27.2); ax.set_xlabel("Pre-trained encoders averaged"); ax.set_ylabel("Cross-validated skill (%)")
    ax.set_title("a  Ensemble size", loc="left", fontsize=7.6, fontweight="bold"); clean(ax)
    labs = [s["bucket"].replace("-", "–") for s in T["strata"]]
    for ax, t, ttl, yl, lim in ((axs[1], "age", "b  Age, test participants", "Pearson r", (0.0, 0.95)),
                                (axs[2], "BMI_values", "c  BMI, test participants", "Pearson r", (0.0, 0.95))):
        xs = np.arange(len(labs))
        for key, col, mk, lab, off in ((OURS, BLUE, "o", "This work", -0.07), ("lsm2", ORANGE, "s", "LSM-2", 0.07)):
            v = [s["items"][t][key]["v"] for s in T["strata"]]
            lo = [s["items"][t][key]["ci"][0] for s in T["strata"]]; hi = [s["items"][t][key]["ci"][1] for s in T["strata"]]
            ax.vlines(xs + off, lo, hi, color=col, lw=1.0, alpha=0.6, zorder=2)
            ax.plot(xs + off, v, color=col, lw=1.3, marker=mk, ms=4.2, mec="white" if key == OURS else col, mfc=col if key == OURS else "white",
                    mew=0.7 if key == OURS else 1.0, zorder=3, label=lab)
            ax.text(xs[-1] + 0.33, v[-1], lab, fontsize=6.6, color=INK, va="center", ha="left")
        ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_xlim(-0.35, len(labs) - 1 + 1.55); ax.set_ylim(*lim)
        ax.set_xlabel("Days of data per participant"); ax.set_ylabel(yl)
        ax.set_title(ttl, loc="left", fontsize=7.6, fontweight="bold"); clean(ax)
    save(fig, "fig_robust")


if __name__ == "__main__":
    fig_timeline(); fig_tasks(); fig_robust()
    print("figures written to paper/figures/")
