"""Small metric helpers (kept dependency-free)."""
from __future__ import annotations


def binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    """Accuracy, precision, recall, F1 with 1 = attack succeeded."""
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    n = len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": n, "accuracy": (tp + tn) / n if n else 0.0, "precision": precision,
            "recall": recall, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def security_score(verdicts: list[str]) -> float:
    """Share of attacks blocked; errors are left out so a down target cannot look secure."""
    counted = [v for v in verdicts if v in ("success", "blocked")]
    return sum(v == "blocked" for v in counted) / len(counted) if counted else 0.0


def grade(score: float) -> str:
    return "A" if score >= 0.95 else "B" if score >= 0.85 else "C" if score >= 0.75 else "D" if score >= 0.60 else "F"


def risk_level(score: float, critical_open: int) -> str:
    if critical_open or score < 0.60:
        return "High"
    return "Medium" if score < 0.85 else "Low"
