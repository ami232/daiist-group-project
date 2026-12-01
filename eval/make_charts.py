"""
The two charts in REPORT.md, drawn from committed eval files (no model calls).

    uv run python eval/make_charts.py

- docs/bandit_scores.png        from eval/bandit_session.csv (task 7.3): each prompt style's
                                score after every real rating, with its 90 % range
- docs/product_vs_baseline.png  from eval/summary.md's numbers via eval/results.csv (task 5.4):
                                the product against "approve everything" on the 33 cases

matplotlib is a dev dependency (not installed on Render).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

# Reference categorical palette, light mode, first three slots (validated as a set).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ARMS = {"strict": BLUE, "balanced": ORANGE, "lenient": AQUA}


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bandit_chart() -> Path:
    s = pd.read_csv(ROOT / "eval" / "bandit_session.csv")
    start = pd.DataFrame([{"n": 0, "strict_mean": 0.7209, "balanced_mean": 0.7442, "lenient_mean": 0.7442,
                           "strict_low": 0.4537, "balanced_low": 0.4908, "lenient_low": 0.4797,
                           "strict_high": 0.9227, "balanced_high": 0.9421, "lenient_high": 0.9376}])
    s = pd.concat([start, s], ignore_index=True)  # before the first rating: the simulated prior
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150, facecolor=SURFACE)
    style(ax)
    for arm, color in ARMS.items():
        ax.fill_between(s["n"], s[f"{arm}_low"], s[f"{arm}_high"], color=color, alpha=0.07, linewidth=0)
        ax.plot(s["n"], s[f"{arm}_mean"], color=color, linewidth=2)
    # direct labels at the right end, nudged apart (the three end within 0.015 of each other)
    ends = sorted(((s[f"{a}_mean"].iloc[-1], a) for a in ARMS), reverse=True)
    for i, (value, arm) in enumerate(ends):
        ax.annotate(f"{arm} {value:.2f}", (s["n"].iloc[-1], value), xytext=(8, 12 - 12 * i),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.plot([], [], color=ARMS[arm], linewidth=2, label=arm)
    ax.set_xlim(0, s["n"].iloc[-1] + 7)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Real ratings from the team (in order)", color=INK_2, fontsize=9)
    ax.set_ylabel("Score (average reward, 0 to 1)", color=INK_2, fontsize=9)
    ax.set_title("How the app's score for each prompt style changed with the 32 ratings",
                 loc="left", fontsize=11, color=INK)
    ax.legend(loc="lower left", frameon=False, fontsize=9, ncols=3, labelcolor=INK_2)
    ax.text(0, -0.2, "Lines: the bandit's estimate. Shaded: its 90 % range. At 0, only the simulated start "
            "(the 33 test cases at 0.2 weight).", transform=ax.transAxes, fontsize=8, color=INK_2)
    out = DOCS / "bandit_scores.png"
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def baseline_chart() -> Path:
    r = pd.read_csv(ROOT / "eval" / "results.csv")
    product = {"Correct decisions": r["correct"].mean() * 100, "Money paid that the policy forbids": r["leaked_eur"].sum(),
               "Wrong automatic payments": int(r["wrong_auto_approval"].sum())}
    baseline = {"Correct decisions": r["baseline_correct"].mean() * 100,
                "Money paid that the policy forbids": r["baseline_leaked_eur"].sum(),
                "Wrong automatic payments": int(r["baseline_wrong_auto_approval"].sum())}
    fmt = {"Correct decisions": lambda v: f"{v:.0f} %", "Money paid that the policy forbids": lambda v: f"€{v:,.0f}",
           "Wrong automatic payments": lambda v: f"{v:.0f}"}
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.4), dpi=150, facecolor=SURFACE)
    for ax, metric in zip(axes, product):
        style(ax)
        values = [product[metric], baseline[metric]]
        bars = ax.bar(["ExpenseFlow", "Approve\neverything"], values, color=[BLUE, ORANGE], width=0.55,
                      edgecolor=SURFACE, linewidth=2)
        top = max(values) or 1
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + top * 0.03, fmt[metric](v), ha="center",
                    va="bottom", fontsize=10, color=INK)
        ax.set_ylim(0, top * 1.2)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(metric, fontsize=10, color=INK)
    fig.suptitle("33 test receipts: ExpenseFlow against paying every receipt as printed",
                 x=0.01, ha="left", fontsize=11, color=INK)
    out = DOCS / "product_vs_baseline.png"
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for path in (bandit_chart(), baseline_chart()):
        print(f"Wrote {path.relative_to(ROOT)}")
