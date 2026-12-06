"""Module 7: Explainable AI (SHAP) for NeuroQ-XAI.

Generates:
- Global SHAP Summary & Feature Importance values + plots (#315C4C, #F2A7B5, #FFF7E8)
- Local patient-level SHAP explanations
- Modality contribution attribution (Speech vs Handwriting vs Molecular Biomarkers)
- Clinical narrative explaining why the prediction was made
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import base64
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover
    shap = None
    SHAP_AVAILABLE = False

from backend.config import PALETTE, FEATURE_MODALITY_MAP, PLOTS_DIR


class NeuroQExplainer:
    """Computes global & local SHAP explanations and modality-level clinical attributions."""

    def __init__(self, model: Any, background_X: np.ndarray, feature_names: List[str]):
        self.model = model
        self.background_X = background_X
        self.feature_names = feature_names
        self.explainer = self._build_explainer()
        self.global_shap_values: Optional[np.ndarray] = None

    def _build_explainer(self):
        if not SHAP_AVAILABLE:
            return None
        try:
            # TreeExplainer works directly for XGBoost / RandomForest / GradientBoosting
            return shap.TreeExplainer(self.model)
        except Exception:
            try:
                bg = shap.kmeans(self.background_X, min(20, len(self.background_X)))
                return shap.KernelExplainer(lambda x: self.model.predict_proba(x)[:, 1], bg)
            except Exception:
                return None

    def _extract_positive_class_shap(self, raw_vals: Any, n_samples: int) -> np.ndarray:
        """Normalize SHAP output shapes across binary TreeExplainer / KernelExplainer versions."""
        if isinstance(raw_vals, list):
            arr = np.asarray(raw_vals[1] if len(raw_vals) > 1 else raw_vals[0], dtype=np.float64)
        else:
            arr = np.asarray(raw_vals, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr[:n_samples, : len(self.feature_names)]

    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values for input matrix X."""
        X_arr = np.atleast_2d(X)
        if self.explainer is not None:
            try:
                raw = self.explainer.shap_values(X_arr)
                return self._extract_positive_class_shap(raw, len(X_arr))
            except Exception:
                pass

        # Deterministic sensitivity fallback if SHAP explainer cannot introspect a kernel model
        base_prob = self.model.predict_proba(self.background_X)[:, 1].mean()
        bg_mean = np.mean(self.background_X, axis=0)
        shap_mat = np.zeros_like(X_arr, dtype=np.float64)
        for i, row in enumerate(X_arr):
            for j in range(X_arr.shape[1]):
                perturbed = row.copy()
                perturbed[j] = bg_mean[j]
                p_full = float(self.model.predict_proba(row.reshape(1, -1))[0, 1])
                p_pert = float(self.model.predict_proba(perturbed.reshape(1, -1))[0, 1])
                shap_mat[i, j] = p_full - p_pert
            # Normalize to match margin from base_prob
            total = np.sum(shap_mat[i])
            target_diff = float(self.model.predict_proba(row.reshape(1, -1))[0, 1]) - base_prob
            if abs(total) > 1e-8:
                shap_mat[i] *= target_diff / total
        return shap_mat

    @staticmethod
    def _fig_to_base64(fig: plt.Figure) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=PALETTE["background"])
        plt.close(fig)
        buf.seek(0)
        return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")

    @staticmethod
    def _modality_of(feat_name: str) -> str:
        if feat_name.startswith("q_emb_"):
            return "Quantum Embedding"
        return FEATURE_MODALITY_MAP.get(feat_name, "Multimodal")

    def compute_global_explanations(self, X_eval: np.ndarray, save_plots: bool = True) -> Dict[str, Any]:
        """Compute global feature importance, modality share, and styled SHAP summary plots."""
        shap_vals = self.compute_shap_values(X_eval)
        self.global_shap_values = shap_vals

        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        total_imp = float(np.sum(mean_abs)) + 1e-9

        global_items = []
        modality_totals = {"Speech": 0.0, "Handwriting": 0.0, "Biomarkers": 0.0, "Quantum Embedding": 0.0}
        for name, val in zip(self.feature_names, mean_abs):
            mod = self._modality_of(name)
            modality_totals[mod] = modality_totals.get(mod, 0.0) + float(val)
            global_items.append(
                {
                    "feature": name,
                    "modality": mod,
                    "mean_abs_shap": round(float(val), 5),
                    "importance_pct": round(float(val) / total_imp * 100.0, 2),
                }
            )
        global_items.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

        modality_pcts = {
            k: round(v / total_imp * 100.0, 2) for k, v in modality_totals.items() if v > 0
        }
        dominant_modality = max(modality_pcts.items(), key=lambda x: x[1])[0] if modality_pcts else "Biomarkers"

        plots = {}
        if save_plots:
            plots["shap_feature_importance"] = self._plot_global_importance(global_items)
            plots["shap_summary"] = self._plot_shap_summary_beeswarm(shap_vals, X_eval)

        return {
            "global_feature_importance": global_items,
            "global_modality_contributions": modality_pcts,
            "dominant_global_modality": dominant_modality,
            "plots": plots,
        }

    def _plot_global_importance(self, items: List[Dict[str, Any]]) -> str:
        """Render global mean(|SHAP|) bar chart in #315C4C, #F2A7B5, #FFF7E8."""
        top = items[:12][::-1]
        names = [d["feature"] for d in top]
        vals = [d["mean_abs_shap"] for d in top]
        colors = [
            PALETTE["accent"] if d["modality"] == "Quantum Embedding" else PALETTE["primary"]
            for d in top
        ]

        fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor=PALETTE["background"])
        ax.set_facecolor(PALETTE["background"])
        bars = ax.barh(names, vals, color=colors, edgecolor=PALETTE["dark_text"], linewidth=0.6)
        ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)", color=PALETTE["dark_text"], fontweight="bold")
        ax.set_title("Global SHAP Feature Importance", color=PALETTE["primary"], fontsize=13, fontweight="bold", pad=12)
        ax.tick_params(colors=PALETTE["dark_text"])
        ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", alpha=0.8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color(PALETTE["primary"])
        ax.spines["bottom"].set_color(PALETTE["primary"])

        for bar in bars:
            w = bar.get_width()
            ax.text(w + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}",
                    va="center", fontsize=8.5, color=PALETTE["dark_text"])

        out_path = PLOTS_DIR / "shap_feature_importance.png"
        fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=PALETTE["background"])
        return self._fig_to_base64(fig)

    def _plot_shap_summary_beeswarm(self, shap_vals: np.ndarray, X_eval: np.ndarray) -> str:
        """Render custom beeswarm SHAP summary plot using the #315C4C -> #FFF7E8 -> #F2A7B5 palette."""
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        order = np.argsort(mean_abs)[-10:]  # top 10
        cmap = LinearSegmentedColormap.from_list(
            "neuroq", [PALETTE["primary"], "#A3B8AE", PALETTE["accent"]]
        )

        fig, ax = plt.subplots(figsize=(8.8, 5.4), facecolor=PALETTE["background"])
        ax.set_facecolor(PALETTE["background"])
        rng = np.random.default_rng(42)

        for y_pos, idx in enumerate(order):
            vals = shap_vals[:, idx]
            feat_vals = X_eval[:, idx]
            norm_f = (feat_vals - np.min(feat_vals)) / (np.ptp(feat_vals) + 1e-8)
            jitter = rng.uniform(-0.22, 0.22, size=len(vals))
            ax.scatter(
                vals,
                np.full_like(vals, y_pos, dtype=float) + jitter,
                c=norm_f,
                cmap=cmap,
                s=22,
                alpha=0.88,
                edgecolors=PALETTE["dark_text"],
                linewidths=0.25,
            )

        ax.axvline(0.0, color=PALETTE["dark_text"], linestyle="--", linewidth=1.0)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([self.feature_names[i] for i in order], color=PALETTE["dark_text"], fontsize=9)
        ax.set_xlabel("SHAP Value (Negative = Healthy Control, Positive = Parkinson's)", color=PALETTE["dark_text"], fontweight="bold")
        ax.set_title("SHAP Summary Plot (Global Feature Impact)", color=PALETTE["primary"], fontsize=13, fontweight="bold", pad=12)
        ax.grid(axis="x", color=PALETTE["grid"], linestyle=":", alpha=0.8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Feature Value (Low -> High)", color=PALETTE["dark_text"])
        cbar.set_ticks([0.0, 1.0])
        cbar.set_ticklabels(["Low", "High"])

        out_path = PLOTS_DIR / "shap_summary.png"
        fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=PALETTE["background"])
        return self._fig_to_base64(fig)

    def explain_local_prediction(
        self,
        x_single: np.ndarray,
        predicted_label: str,
        risk_pct: float,
    ) -> Dict[str, Any]:
        """Compute local SHAP explanation, dominant modality, and clinical text summary."""
        x_row = np.atleast_2d(x_single)
        local_shap = self.compute_shap_values(x_row)[0]

        modality_abs = {"Speech": 0.0, "Handwriting": 0.0, "Biomarkers": 0.0, "Quantum Embedding": 0.0}
        contributions = []
        for name, sv, fval in zip(self.feature_names, local_shap, x_row[0]):
            mod = self._modality_of(name)
            modality_abs[mod] = modality_abs.get(mod, 0.0) + abs(float(sv))
            contributions.append(
                {
                    "feature": name,
                    "modality": mod,
                    "scaled_value": round(float(fval), 4),
                    "shap_value": round(float(sv), 5),
                    "direction": "Increases PD Risk" if sv >= 0 else "Supports Healthy Control",
                }
            )

        contributions.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        total_abs = sum(modality_abs.values()) + 1e-9
        modality_pcts = {
            k: round(v / total_abs * 100.0, 2) for k, v in modality_abs.items() if v > 0
        }

        # Identify dominant clinical modality (excluding pure quantum embedding if clinical modalities exist)
        clinical_mods = {k: v for k, v in modality_pcts.items() if k != "Quantum Embedding"}
        dominant_modality = (
            max(clinical_mods.items(), key=lambda x: x[1])[0]
            if clinical_mods
            else max(modality_pcts.items(), key=lambda x: x[1])[0]
        )

        top3 = contributions[:3]
        reasons = ", ".join(
            f"{item['feature']} ({item['modality']}, SHAP {item['shap_value']:+.3f})"
            for item in top3
        )
        narrative = (
            f"The NeuroQ-XAI model classified this case as {predicted_label} "
            f"(Parkinson's risk: {risk_pct:.1f}%). "
            f"The {dominant_modality} modality contributed most strongly to this decision "
            f"({modality_pcts.get(dominant_modality, 0.0):.1f}% of attribution). "
            f"Top local drivers: {reasons}."
        )

        local_plot_b64 = self._plot_local_waterfall(contributions[:10], predicted_label)

        return {
            "local_contributions": contributions,
            "modality_contributions": modality_pcts,
            "dominant_modality": dominant_modality,
            "narrative": narrative,
            "local_shap_plot": local_plot_b64,
        }

    def _plot_local_waterfall(self, top_items: List[Dict[str, Any]], predicted_label: str) -> str:
        """Plot patient-level signed SHAP contributions in #315C4C (Healthy) and #F2A7B5 (PD)."""
        ordered = top_items[::-1]
        labels = [d["feature"] for d in ordered]
        vals = [d["shap_value"] for d in ordered]
        colors = [PALETTE["accent"] if v >= 0 else PALETTE["primary"] for v in vals]

        fig, ax = plt.subplots(figsize=(8.2, 4.6), facecolor=PALETTE["background"])
        ax.set_facecolor(PALETTE["background"])
        ax.barh(labels, vals, color=colors, edgecolor=PALETTE["dark_text"], linewidth=0.6)
        ax.axvline(0.0, color=PALETTE["dark_text"], linewidth=1.0)
        ax.set_xlabel("Local SHAP Contribution (Rose = Toward PD, Sage = Toward Healthy)", color=PALETTE["dark_text"], fontweight="bold")
        ax.set_title(f"Local Patient Explanation — {predicted_label}", color=PALETTE["primary"], fontsize=12.5, fontweight="bold")
        ax.tick_params(colors=PALETTE["dark_text"])
        ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", alpha=0.8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        out_path = PLOTS_DIR / "shap_local_waterfall.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["background"])
        return self._fig_to_base64(fig)
