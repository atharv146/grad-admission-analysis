"""
The ONE secondary analysis this project runs on Opportunity Insights'
Mobility Report Cards data. It is completely separate from the prediction
task above: no model here, no admissions "chance" of any kind, and it says
nothing about any individual student. It exists to (a) demonstrate the
evidence dataset is real and usable, and (b) produce the one figure the
limitations section leans on.

Question asked: at colleges with higher average SAT scores, is the share
of students from bottom-income-quintile families lower? (i.e. does
selectivity, proxied by SAT average, track with income access?)

This is table2 (mobility outcomes by college x parent-income quintile)
joined to table10 (college characteristics incl. SAT average) on
`super_opeid`, both pulled directly from opportunityinsights.org -- see
src/download_data.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "evidence"
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def load_merged() -> pd.DataFrame:
    table2 = pd.read_csv(DATA_DIR / "mrc_table2.csv")
    table10 = pd.read_csv(DATA_DIR / "mrc_table10.csv")

    merged = table2.merge(
        table10[["super_opeid", "sat_avg_2013", "scorecard_rej_rate_2013"]],
        on="super_opeid",
        how="inner",
    )
    # par_q1 = share of a college's students whose parents are in the
    # bottom household-income quintile nationally. sat_avg_2013 = the
    # college's average combined SAT score. Both need to be non-missing.
    merged = merged.dropna(subset=["sat_avg_2013", "par_q1"])
    return merged


def plot_test_scores_vs_income_access(merged: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(merged["sat_avg_2013"], merged["par_q1"] * 100, alpha=0.35, s=18, color="#4C72B0")

    corr = merged["sat_avg_2013"].corr(merged["par_q1"])
    ax.set_xlabel("College average SAT score (2013)")
    ax.set_ylabel("% of students from bottom-income-quintile families")
    ax.set_title(
        f"Selectivity vs. income access across {len(merged):,} U.S. colleges\n"
        f"(Pearson r = {corr:.2f})",
        fontsize=12,
        fontweight="bold",
    )
    ax.annotate(
        "Evidence for the limitations section only --\n"
        "not part of the prediction task, no individual students here.",
        xy=(0.02, 0.02),
        xycoords="axes fraction",
        fontsize=8,
        style="italic",
        color="dimgray",
    )
    fig.tight_layout()
    path = FIGURES_DIR / "evidence_selectivity_vs_income_access.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def summarize(merged: pd.DataFrame) -> str:
    corr = merged["sat_avg_2013"].corr(merged["par_q1"])
    top_decile = merged.sort_values("sat_avg_2013", ascending=False).head(int(len(merged) * 0.1))
    bottom_decile = merged.sort_values("sat_avg_2013", ascending=True).head(int(len(merged) * 0.1))
    return (
        f"Across {len(merged):,} colleges with both figures published, average SAT score and "
        f"share of bottom-income-quintile students correlate at r = {corr:.2f}. "
        f"The top SAT decile draws {top_decile['par_q1'].mean() * 100:.1f}% of students from "
        f"bottom-income-quintile families on average; the bottom SAT decile draws "
        f"{bottom_decile['par_q1'].mean() * 100:.1f}%. This is descriptive, college-level, and "
        f"says nothing about any individual applicant -- exactly the granularity Opportunity "
        f"Insights' own data stops at, even with IRS-linked records on 30 million students."
    )


if __name__ == "__main__":
    merged = load_merged()
    path = plot_test_scores_vs_income_access(merged)
    print(f"Saved {path}")
    print(summarize(merged))
