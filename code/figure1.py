"""Figure 1: standardised probability of substitution at each opportunity, 2023-24. Writes OUT/figure1.pdf. Needs matplotlib."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paths import OUT, load
from sequences import PERIODS

SEASON = "2023-24"
STYLE = {
    "threshold": (-0.05, "#1b4f8a", "o", "-", "Fourth foul", "4th"),
    "comparison": (0.05, "#b5521b", "s", "--", "Second or third foul", "2nd or 3rd"),
}


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.9, bottom=0.36, wspace=0.08)
    for a, letter, period, title in zip(axes, "AB", PERIODS, ("Third quarter", "Fourth quarter and overtime")):
        x = load("main_analysis.json")[SEASON][period]["all_recorded"]["main"]
        for g, (shift, colour, marker, line, label, short) in STYLE.items():
            h = 100 * np.array(x["estimate"][f"{g}.hazard"][:4])
            low, high = 100 * np.array(x["interval"][f"{g}.hazard"][:4]).T
            a.errorbar(
                np.arange(1, 5) + shift,
                h,
                [h - low, high - h],
                color=colour,
                marker=marker,
                ls=line,
                ms=4,
                lw=1.2,
                capsize=2,
                label=label,
            )
            y = -0.30 if g == "threshold" else -0.40  # substitutions / sequences at risk below the axis
            for j in range(4):
                n = x["estimate"][f"{g}.at_risk"][j]
                a.text(
                    j + 1,
                    y,
                    f"{n * x['estimate'][f'{g}.hazard_observed'][j]:.0f}/{n:,.0f}",
                    transform=a.get_xaxis_transform(),
                    ha="center",
                    fontsize=7,
                    color=colour,
                )
            if letter == "A":
                a.text(-0.02, y, short, transform=a.transAxes, ha="right", fontsize=7, color=colour)
        a.set_title(title, fontsize=9)
        a.text(0, 1.045, letter, transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom")
        a.set(xticks=range(1, 5), xlim=(0.5, 4.5), ylim=(0, 56), xlabel="Opportunity after the foul")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", lw=0.3)
    axes[0].set_ylabel("Probability of substitution (%)")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figure1.pdf", metadata={"CreationDate": None})
    print(f"wrote {OUT / 'figure1.pdf'}")


if __name__ == "__main__":
    main()
