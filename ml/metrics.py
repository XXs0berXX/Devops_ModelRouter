"""Metrics and the tau (confidence threshold) choice."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def choose_tau(
    y_true, proba: np.ndarray, classes: list[str], target_precision: float, min_tau: float = 0.5
) -> dict:
    """Lowest tau where messages with confidence >= tau are routed correctly
    at least `target_precision` of the time. Lower tau = more messages handled
    automatically, so we want the lowest one that is still safe."""
    y_true = np.asarray(y_true)
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    correct = pred == y_true
    for tau in np.round(np.arange(min_tau, 1.00, 0.01), 2):
        mask = conf >= tau
        if mask.sum() == 0:
            break
        prec = correct[mask].mean()
        if prec >= target_precision:
            return {
                "tau": float(tau),
                "auto_precision": float(prec),
                "coverage": float(mask.mean()),
                "met_target": True,
            }
    return {
        "tau": 0.99,
        "auto_precision": float(correct[conf >= 0.99].mean()) if (conf >= 0.99).any() else 0.0,
        "coverage": float((conf >= 0.99).mean()),
        "met_target": False,
    }


def evaluate(y_true, proba: np.ndarray, classes: list[str], tau: float) -> dict:
    y_true = np.asarray(y_true)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    mask = conf >= tau
    per_class = f1_score(y_true, pred, labels=classes, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=classes, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "auto_precision": float((pred[mask] == y_true[mask]).mean()) if mask.any() else 0.0,
        "coverage": float(mask.mean()),
        **{f"f1_{c}": float(f) for c, f in zip(classes, per_class, strict=True)},
        "confusion": confusion_matrix(y_true, pred, labels=classes).tolist(),
        "n": int(len(y_true)),
    }


def confusion_png(cm: list[list[int]], classes: list[str], path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
