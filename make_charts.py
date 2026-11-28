"""
Generate the README charts from the outputs of step1_baseline.py and
step2_features.py: a calibration (reliability) chart for the logistic
model vs. the market, and a bar chart comparing Brier scores across all
four approaches on the same walk-forward test set.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import brier_score_loss

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"

BLUE, GREEN, MAGENTA, YELLOW, AQUA = "#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "sans-serif"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK_PRIMARY,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
})

g = pd.read_csv("games_step2.csv")
test = g[(g.season >= 2014) & g.market_prob.notna() & g.p_lr.notna()].copy()
y = test.home_win.values

# ---------- Chart 1: calibration / reliability diagram ----------
fig, ax = plt.subplots(figsize=(6.4, 6), dpi=150)
ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color=INK_MUTED, zorder=1,
        label="Perfect calibration")

edges = np.linspace(0, 1, 11)
for col, color, label in [("p_lr", BLUE, "Logistic model"), ("market_prob", GREEN, "Market (no-vig)")]:
    bin_idx = pd.cut(test[col], edges, include_lowest=True)
    stats = test.groupby(bin_idx, observed=True).agg(
        pred=(col, "mean"), actual=("home_win", "mean"), n=(col, "size"))
    stats = stats[stats.n >= 20]
    ax.plot(stats.pred, stats.actual, marker="o", markersize=8, linewidth=2,
            color=color, label=label, zorder=3)

ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
ax.grid(axis="both", color=GRID, linewidth=0.8, zorder=0)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.set_xlabel("Predicted probability of home win")
ax.set_ylabel("Actual home win rate")
ax.set_title("Calibration: model vs. market", color=INK_PRIMARY, fontsize=14, weight="bold", loc="left")
ax.text(0, 1.06, "Walk-forward test, 2014-2026 · 10 equal-width bins, min 20 games/bin",
        transform=ax.transAxes, color=INK_SECONDARY, fontsize=9)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.94))
fig.tight_layout()
fig.savefig("assets/calibration_chart.png")
plt.close(fig)

# ---------- Chart 2: model vs. market, Brier score ----------
rows = [
    ("Always\nhome", np.full(len(y), y.mean()), BLUE),
    ("Elo\n(step 1)", test.elo_prob, GREEN),
    ("Logistic\n+ features", test.p_lr, MAGENTA),
    ("XGBoost\n+ features", test.p_xgb, YELLOW),
    ("Market", test.market_prob, AQUA),
]
labels = [r[0] for r in rows]
briers = [brier_score_loss(y, r[1]) for r in rows]
colors = [r[2] for r in rows]

fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
bars = ax.bar(labels, briers, color=colors, width=0.62, zorder=2)
for bar, val in zip(bars, briers):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.003, f"{val:.4f}",
            ha="center", va="bottom", color=INK_PRIMARY, fontsize=10, weight="bold")

ax.set_ylim(0, max(briers) * 1.18)
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.set_ylabel("Brier score (lower is better)")
ax.set_title("Adding features closes the gap but doesn't beat the market",
              color=INK_PRIMARY, fontsize=13, weight="bold", loc="left")
ax.text(0, 1.06, "Same walk-forward test set, 2014-2026 (n = %d games)" % len(test),
        transform=ax.transAxes, color=INK_SECONDARY, fontsize=9)
fig.tight_layout()
fig.savefig("assets/model_vs_market.png")
plt.close(fig)

print("Wrote assets/calibration_chart.png and assets/model_vs_market.png")
