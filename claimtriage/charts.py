"""Matplotlib charts written to outputs/."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

QUEUE_ORDER = ["fast_track", "standard_adjuster", "senior_adjuster", "special_investigation_review"]
QUEUE_LABELS = ["Fast-track (STP)", "Standard adjuster", "Senior adjuster", "SIU review flag"]
COLORS = ["#2a9d8f", "#4c78a8", "#e9a23b", "#c8553d"]


def queue_distribution(counts: Dict[str, int], path: Path) -> Path:
    vals = [counts.get(q, 0) for q in QUEUE_ORDER]
    total = sum(vals) or 1
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh(QUEUE_LABELS[::-1], vals[::-1], color=COLORS[::-1])
    for b, v in zip(bars, vals[::-1]):
        ax.text(b.get_width() + total * 0.005, b.get_y() + b.get_height() / 2,
                f"{v} ({v / total:.1%})", va="center", fontsize=10)
    ax.set_xlabel("Claims (held-out test set)")
    ax.set_title("FNOL triage: queue distribution")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, max(vals) * 1.25 if max(vals) else 1)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def confusion(cm: List[List[int]], labels: List[str], path: Path, title: str) -> Path:
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted severity")
    ax.set_ylabel("True severity")
    ax.set_title(title)
    thr = arr.max() / 2 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center",
                    color="white" if arr[i, j] > thr else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def field_accuracy(acc: Dict[str, float], fields: List[str], path: Path) -> Path:
    vals = [acc[f] for f in fields]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh(fields[::-1], vals[::-1], color="#4c78a8")
    for b, v in zip(bars, vals[::-1]):
        ax.text(min(v, 1.0) + 0.005, b.get_y() + b.get_height() / 2, f"{v:.1%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Exact-match accuracy vs gold labels (all claims)")
    ax.set_title("Rule-based structured extraction: field accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
