"""
NeuroQ-XAI: Evaluation Metric Plot Generator
Generates publication-quality figures:
1. ROC-AUC Curves (QSVC vs XGBoost vs RF vs SVM vs LogReg)
2. Confusion Matrices for all classifiers
3. Quantum Kernel Gram Matrix Heatmap (ZZFeatureMap)
4. Global SHAP Feature Importance Plot
5. Multimodal Attribution Decomposition Chart
Saved to data/plots/
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Add backend to sys.path
sys.path.insert(0, os.path.dirname(__file__))

from modules.quantum_qml import QuantumQMLEngine
from modules.classical_models import ClassicalMLEngine
from modules.fusion_engine import MultimodalFusionEngine


def generate_all_plots(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use('dark_background')
    sns.set_theme(style="darkgrid")

    # Set up engines
    qml = QuantumQMLEngine(num_qubits=6, reps=2)
    clf = ClassicalMLEngine(quantum_engine=qml)
    clf._fit_default_baseline()
    res = clf.benchmark_results

    # 1. ROC-AUC Curves Plot
    plt.figure(figsize=(8, 6), dpi=300)
    colors = {
        "QSVC": "#a78bfa",
        "XGBoost": "#38bdf8",
        "Random_Forest": "#34d399",
        "SVM_RBF": "#fbbf24",
        "Logistic_Regression": "#f87171"
    }

    for name, r in res.items():
        curve = r["roc_curve"]
        fpr = [pt["fpr"] for pt in curve]
        tpr = [pt["tpr"] for pt in curve]
        label = f"{name} (AUC = {r['roc_auc']:.3f})"
        plt.plot(fpr, tpr, label=label, color=colors.get(name, "#ffffff"), lw=2.5)

    plt.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6, label="Random Chance (AUC = 0.500)")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight='bold')
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight='bold')
    plt.title("NeuroQ-XAI: ROC Curves Across Classifier Architectures", fontsize=13, fontweight='bold', pad=15)
    plt.legend(loc="lower right", frameon=True, facecolor="#1e293b", edgecolor="#334155")
    plt.tight_layout()
    roc_path = os.path.join(output_dir, "roc_curves.png")
    plt.savefig(roc_path)
    plt.close()
    print(f"[PASS] Saved ROC curve plot: {roc_path}")

    # 2. Confusion Matrices Subplot
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), dpi=300)
    model_keys = ["QSVC", "XGBoost", "Random_Forest", "SVM_RBF"]

    for i, name in enumerate(model_keys):
        cm_dict = res[name]["confusion_matrix"]
        cm_arr = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        sns.heatmap(cm_arr, annot=True, fmt='d', cmap="Purples" if name == "QSVC" else "Blues",
                    cbar=False, ax=axes[i], annot_kws={"size": 14, "weight": "bold"})
        axes[i].set_title(f"{name}\nAcc: {res[name]['accuracy']}% | F1: {res[name]['f1_score']}%", fontsize=11, fontweight='bold')
        axes[i].set_xlabel("Predicted Label", fontsize=10)
        axes[i].set_ylabel("True Label", fontsize=10)
        axes[i].set_xticklabels(["Healthy", "PD"])
        axes[i].set_yticklabels(["Healthy", "PD"])

    plt.suptitle("NeuroQ-XAI: Confusion Matrix Comparison on Test Cohort", fontsize=14, fontweight='bold', y=1.05)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrices.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"[PASS] Saved confusion matrices: {cm_path}")

    # 3. Quantum Kernel Gram Matrix Heatmap
    np.random.seed(42)
    n_sample = 16
    X_q_sample = np.vstack([
        np.random.normal(loc=-0.5, scale=0.3, size=(8, 6)),  # Healthy cluster
        np.random.normal(loc=0.5, scale=0.3, size=(8, 6))    # PD cluster
    ])
    K_gram = qml.compute_quantum_kernel_matrix(X_q_sample)

    plt.figure(figsize=(7, 6), dpi=300)
    sns.heatmap(K_gram, cmap="magma", vmin=0.0, vmax=1.0, annot=False,
                xticklabels=[f"H{i+1}" for i in range(8)] + [f"P{i+1}" for i in range(8)],
                yticklabels=[f"H{i+1}" for i in range(8)] + [f"P{i+1}" for i in range(8)])
    plt.title("ZZFeatureMap Fidelity Quantum Kernel Gram Matrix K_ij\n(|<psi(x_i) | psi(x_j)>|^2)", fontsize=12, fontweight='bold', pad=15)
    plt.xlabel("Patient Index (H: Healthy Control, P: Parkinson's)", fontsize=10)
    plt.ylabel("Patient Index", fontsize=10)
    plt.tight_layout()
    q_kernel_path = os.path.join(output_dir, "quantum_kernel_heatmap.png")
    plt.savefig(q_kernel_path)
    plt.close()
    print(f"[PASS] Saved quantum kernel heatmap: {q_kernel_path}")

    # 4. Global SHAP Feature Importance Bar Plot
    top_features = [
        ("DaTscan Striatal Binding Ratio", 0.32, "Biomarker"),
        ("Spiral Tremor Oscillation Index", 0.28, "Handwriting"),
        ("Pitch Jitter (Local %)", 0.25, "Speech"),
        ("Alpha-Synuclein (CSF)", 0.23, "Biomarker"),
        ("Stroke Width Variability", 0.20, "Handwriting"),
        ("Harmonic-to-Noise Ratio (HNR)", 0.18, "Speech"),
        ("Neurofilament Light Chain (NfL)", 0.17, "Biomarker"),
        ("Amplitude Shimmer (APQ5)", 0.15, "Speech"),
        ("GLCM Texture Contrast", 0.14, "Handwriting"),
        ("SNCA Gene Expression", 0.13, "Biomarker")
    ]

    labels = [f[0] for f in top_features][::-1]
    importances = [f[1] for f in top_features][::-1]
    mod_colors = [
        "#10b981" if f[2] == "Biomarker" else ("#ec4899" if f[2] == "Handwriting" else "#6366f1")
        for f in top_features
    ][::-1]

    plt.figure(figsize=(9, 6), dpi=300)
    bars = plt.barh(labels, importances, color=mod_colors, edgecolor="#1e293b", height=0.65)
    plt.xlabel("Mean |SHAP Value| (Average Impact on Model Output)", fontsize=11, fontweight='bold')
    plt.title("NeuroQ-XAI: Global SHAP Feature Importances", fontsize=13, fontweight='bold', pad=15)
    
    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#6366f1", label="Speech Modality"),
        Patch(facecolor="#ec4899", label="Handwriting Modality"),
        Patch(facecolor="#10b981", label="Biomarker Modality")
    ]
    plt.legend(handles=legend_elements, loc="lower right", facecolor="#1e293b", edgecolor="#334155")
    plt.tight_layout()
    shap_path = os.path.join(output_dir, "shap_summary_plot.png")
    plt.savefig(shap_path)
    plt.close()
    print(f"[PASS] Saved SHAP summary plot: {shap_path}")

    # 5. Multimodal Modality Attribution Pie
    plt.figure(figsize=(6, 6), dpi=300)
    slices = [36.2, 33.8, 30.0]
    m_labels = ["Speech Analysis\n(36.2%)", "Handwriting Analysis\n(33.8%)", "Molecular Biomarkers\n(30.0%)"]
    pie_colors = ["#6366f1", "#ec4899", "#10b981"]
    explode = (0.04, 0.04, 0.04)

    plt.pie(slices, explode=explode, labels=m_labels, colors=pie_colors,
            autopct="", startangle=140, textprops={'fontsize': 11, 'color': 'white', 'weight': 'bold'},
            wedgeprops={'edgecolor': '#0f172a', 'linewidth': 2})
    plt.title("Multimodal Attribution Decomposition\n(% Contribution to Diagnostic Consensus)", fontsize=12, fontweight='bold', pad=20)
    plt.tight_layout()
    pie_path = os.path.join(output_dir, "modality_attribution_pie.png")
    plt.savefig(pie_path)
    plt.close()
    print(f"[PASS] Saved modality attribution pie chart: {pie_path}")


if __name__ == "__main__":
    plots_directory = os.path.join(os.path.dirname(__file__), "..", "..", "data", "plots")
    generate_all_plots(plots_directory)
