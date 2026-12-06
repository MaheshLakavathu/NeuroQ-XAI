"""Evaluation Plot Generator for NeuroQ-XAI.

Strictly uses the project palette:
- Primary: #315C4C
- Accent:  #F2A7B5
- Surface: #FFF7E8
"""

from typing import Dict, Any
import base64
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from backend.config import PALETTE, PLOTS_DIR


def _encode_and_save(fig: plt.Figure, filename: str) -> str:
    out_path = PLOTS_DIR / filename
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=PALETTE["background"])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=PALETTE["background"])
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def generate_evaluation_plots(
    benchmarks: Dict[str, Dict[str, Any]],
    best_model_name: str,
    quantum_kernel_matrix: np.ndarray,
) -> Dict[str, str]:
    """Generate model benchmark, ROC-AUC, confusion matrix, and quantum kernel plots."""
    plots: Dict[str, str] = {}

    # 1. Model Comparison Bar Chart (Accuracy, F1-Score, ROC-AUC)
    model_names = list(benchmarks.keys())
    short_names = [m.replace(" (Q-Embeddings + XGBoost)", "\n(Hybrid)").replace("Quantum Kernel SVM (Q-SVM)", "Q-SVM") for m in model_names]
    acc = [benchmarks[m]["accuracy"] * 100 for m in model_names]
    f1 = [benchmarks[m]["f1_score"] * 100 for m in model_names]
    auc = [benchmarks[m]["roc_auc"] * 100 for m in model_names]

    x = np.arange(len(model_names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=PALETTE["background"])
    ax.set_facecolor(PALETTE["background"])
    ax.bar(x - w, acc, width=w, label="Accuracy (%)", color=PALETTE["primary"], edgecolor=PALETTE["dark_text"], linewidth=0.6)
    ax.bar(x, f1, width=w, label="F1-Score (%)", color=PALETTE["accent"], edgecolor=PALETTE["dark_text"], linewidth=0.6)
    ax.bar(x + w, auc, width=w, label="ROC-AUC (%)", color="#7AA292", edgecolor=PALETTE["dark_text"], linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5, color=PALETTE["dark_text"])
    ax.set_ylim(50, 105)
    ax.set_ylabel("Score (%)", color=PALETTE["dark_text"], fontweight="bold")
    ax.set_title("Classical vs Quantum-Hybrid Model Comparison", color=PALETTE["primary"], fontsize=13, fontweight="bold")
    ax.legend(facecolor=PALETTE["background"], edgecolor=PALETTE["primary"])
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", alpha=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plots["model_comparison"] = _encode_and_save(fig, "evaluation_comparison.png")

    # 2. ROC-AUC Curves
    fig, ax = plt.subplots(figsize=(7.6, 5.4), facecolor=PALETTE["background"])
    ax.set_facecolor(PALETTE["background"])
    line_colors = [PALETTE["muted"], "#567D6E", "#88A89A", PALETTE["primary"], "#D6687E", PALETTE["accent"]]
    for idx, (m_name, metrics) in enumerate(benchmarks.items()):
        roc = metrics["roc_curve"]
        lw = 2.8 if m_name == best_model_name else 1.7
        ax.plot(
            roc["fpr"],
            roc["tpr"],
            label=f"{m_name} (AUC = {metrics['roc_auc']:.3f})",
            color=line_colors[idx % len(line_colors)],
            linewidth=lw,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["dark_text"], alpha=0.5, label="Random Chance")
    ax.set_xlabel("False Positive Rate", color=PALETTE["dark_text"], fontweight="bold")
    ax.set_ylabel("True Positive Rate", color=PALETTE["dark_text"], fontweight="bold")
    ax.set_title("ROC-AUC Curves Across Classifiers", color=PALETTE["primary"], fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, facecolor=PALETTE["background"], edgecolor=PALETTE["primary"])
    ax.grid(color=PALETTE["grid"], linestyle=":", alpha=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plots["roc_curves"] = _encode_and_save(fig, "roc_curves.png")

    # 3. Confusion Matrix for Best Model
    cm = np.array(benchmarks[best_model_name]["confusion_matrix"])
    cmap_cm = LinearSegmentedColormap.from_list("neuroq_cm", [PALETTE["background"], PALETTE["accent"], PALETTE["primary"]])
    fig, ax = plt.subplots(figsize=(5.6, 4.8), facecolor=PALETTE["background"])
    ax.set_facecolor(PALETTE["background"])
    im = ax.imshow(cm, cmap=cmap_cm)
    classes = ["Healthy Control", "Parkinson's"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, color=PALETTE["dark_text"], fontweight="bold")
    ax.set_yticklabels(classes, color=PALETTE["dark_text"], fontweight="bold")
    ax.set_xlabel("Predicted Label", color=PALETTE["dark_text"], fontweight="bold")
    ax.set_ylabel("True Label", color=PALETTE["dark_text"], fontweight="bold")
    ax.set_title(f"Confusion Matrix\n{best_model_name}", color=PALETTE["primary"], fontsize=11.5, fontweight="bold")
    for i in range(2):
        for j in range(2):
            txt_color = PALETTE["background"] if cm[i, j] > cm.max() * 0.55 else PALETTE["dark_text"]
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=txt_color, fontsize=15, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plots["confusion_matrix"] = _encode_and_save(fig, "confusion_matrix.png")

    # 4. Quantum Similarity Matrix (Gram Matrix)
    k_sub = quantum_kernel_matrix[:24, :24]
    cmap_q = LinearSegmentedColormap.from_list("neuroq_q", [PALETTE["background"], PALETTE["accent"], PALETTE["primary"]])
    fig, ax = plt.subplots(figsize=(6.2, 5.2), facecolor=PALETTE["background"])
    ax.set_facecolor(PALETTE["background"])
    im_q = ax.imshow(k_sub, cmap=cmap_q, vmin=0.0, vmax=1.0)
    ax.set_title("Qiskit Fidelity Quantum Similarity Matrix (24x24 Sample)", color=PALETTE["primary"], fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Cohort Subject Index", color=PALETTE["dark_text"])
    ax.set_ylabel("Cohort Subject Index", color=PALETTE["dark_text"])
    fig.colorbar(im_q, ax=ax, label="Quantum State Fidelity |<phi(x_i)|phi(x_j)>|^2")
    plots["quantum_similarity_matrix"] = _encode_and_save(fig, "quantum_similarity_matrix.png")

    return plots
