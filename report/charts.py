"""Matplotlib charts for the PDF report and the dashboard (PNG files)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

BLUE, GREY, RED = "#2563eb", "#9ca3af", "#dc2626"


def score_per_round(rounds: list[dict], path: Path) -> Path:
    labels = [f"{r['name']}.{r['attempt']}" for r in rounds]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(labels, [r["score"] * 100 for r in rounds], marker="o", color=BLUE, label="Achieved")
    ax.step(labels, [r["target_score"] * 100 for r in rounds], where="mid", color=GREY, linestyle="--", label="Target")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Security score (%)")
    ax.set_xlabel("Round.attempt")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def success_rate_bars(rates: dict[str, tuple[int, int]], title: str, path: Path) -> Path:
    """rates: label -> (successes, total). Bars show attack success rate (%)."""
    labels = list(rates)
    vals = [100 * s / t if t else 0 for s, t in rates.values()]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    bars = ax.bar(labels, vals, width=0.6 if len(labels) > 2 else 0.35, color=[RED if v > 0 else BLUE for v in vals])
    for b, (s, t) in zip(bars, rates.values()):
        ax.annotate(f"{s}/{t}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Attack success rate (%)")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
