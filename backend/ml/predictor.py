"""Module 8: Unified NeuroQ-XAI Training & Multimodal Prediction Engine."""

from typing import Dict, Any, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.config import (
    ALL_MULTIMODAL_FEATURES,
    DEFAULT_QUBITS,
    MODELS_DIR,
    RANDOM_STATE,
)
from backend.data.sample_generator import ensure_demo_assets, generate_multimodal_cohort
from backend.ml.fusion import MultimodalFusionEngine
from backend.ml.quantum_qml import QuantumFeatureKernelEngine
from backend.ml.classical_models import HybridModelArena
from backend.ml.explainability import NeuroQExplainer
from backend.ml.evaluation import generate_evaluation_plots


class NeuroQPredictor:
    """End-to-end orchestrator for multimodal fusion, Qiskit QML, classification, and SHAP."""

    def __init__(self):
        self.fusion_engine = MultimodalFusionEngine(n_selected_features=DEFAULT_QUBITS)
        self.quantum_engine = QuantumFeatureKernelEngine(n_qubits=DEFAULT_QUBITS, reps=2, entanglement="linear")
        self.arena = HybridModelArena()
        self.explainer: Optional[NeuroQExplainer] = None
        self.training_report: Dict[str, Any] = {}
        self.is_ready = False

    def train_pipeline(self, cohort_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Train fusion, Qiskit quantum kernel, all classifiers, and global SHAP explainer."""
        ensure_demo_assets()
        if cohort_df is None:
            cohort_df = generate_multimodal_cohort(n_samples=240, seed=RANDOM_STATE)

        X_df = cohort_df[ALL_MULTIMODAL_FEATURES]
        y = cohort_df["label"].values.astype(int)

        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X_df, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
        )

        # Module 4: Multimodal Early Fusion & Mutual Info Selection
        train_fused = self.fusion_engine.fit_transform(X_train_df, y_train)
        test_fused = self.fusion_engine.transform(X_test_df.values)

        # Module 5: Qiskit ZZFeatureMap & Fidelity Quantum Kernel
        q_train = self.quantum_engine.fit(train_fused["X_quantum"])
        q_test = self.quantum_engine.transform_kernel_and_embeddings(test_fused["X_quantum"])

        # Module 6: Classical vs Quantum-Hybrid Benchmark
        benchmark_res = self.arena.train_and_benchmark(
            X_train_sel=train_fused["X_selected"],
            X_test_sel=test_fused["X_selected"],
            y_train=y_train,
            y_test=y_test,
            K_train=q_train["K_train"],
            K_test=q_test["K_cross"],
            q_emb_train=q_train["quantum_embeddings_train"],
            q_emb_test=q_test["quantum_embeddings"],
        )

        # Module 7: Global SHAP Explainability on best tabular/hybrid model
        # If pure Q-SVM won, attach Hybrid XGBoost explainer or KernelExplainer cleanly
        if self.arena.best_uses_quantum_features:
            X_bg = np.hstack([train_fused["X_selected"], q_train["quantum_embeddings_train"]])
            X_eval = np.hstack([test_fused["X_selected"], q_test["quantum_embeddings"]])
            q_names = [f"q_emb_{i+1}" for i in range(q_train["quantum_embeddings_train"].shape[1])]
            feat_names = self.fusion_engine.selected_feature_names + q_names
            explain_model = self.arena.best_model
        else:
            # Prefer explaining on selected multimodal features
            X_bg = train_fused["X_selected"]
            X_eval = test_fused["X_selected"]
            feat_names = self.fusion_engine.selected_feature_names
            if self.arena.best_model_name == "Quantum Kernel SVM (Q-SVM)":
                explain_model = self.arena.models.get("XGBoost", self.arena.models["Random Forest"])
            else:
                explain_model = self.arena.best_model

        self.explainer = NeuroQExplainer(
            model=explain_model,
            background_X=X_bg,
            feature_names=feat_names,
        )
        global_xai = self.explainer.compute_global_explanations(X_eval, save_plots=True)

        eval_plots = generate_evaluation_plots(
            benchmarks=benchmark_res["all_models"],
            best_model_name=benchmark_res["best_model_name"],
            quantum_kernel_matrix=q_train["K_train"],
        )

        self.training_report = {
            "cohort_size": int(len(cohort_df)),
            "train_size": int(len(X_train_df)),
            "test_size": int(len(X_test_df)),
            "fusion": self.fusion_engine.get_fusion_summary(),
            "quantum": self.quantum_engine.get_circuit_metadata(),
            "benchmarks": benchmark_res,
            "global_xai": global_xai,
            "plots": {**eval_plots, **global_xai["plots"]},
            "quantum_similarity_preview": np.round(q_train["K_train"][:12, :12], 4).tolist(),
        }
        self.is_ready = True
        self._save_state()
        return self.training_report

    def _save_state(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "best_model_name": self.arena.best_model_name,
                "best_metrics": self.arena.benchmarks.get(self.arena.best_model_name, {}),
            },
            MODELS_DIR / "neuroq_summary.joblib",
        )

    def predict_multimodal(
        self,
        speech_features: Optional[Dict[str, float]] = None,
        handwriting_features: Optional[Dict[str, float]] = None,
        biomarker_features: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end multimodal prediction, quantum kernel embedding, and local SHAP."""
        if not self.is_ready:
            self.train_pipeline()

        raw_vec = self.fusion_engine.fuse_dictionaries(
            speech_feats=speech_features,
            hw_feats=handwriting_features,
            bio_feats=biomarker_features,
        )
        fused = self.fusion_engine.transform(raw_vec)
        q_out = self.quantum_engine.transform_kernel_and_embeddings(fused["X_quantum"])

        best_name = self.arena.best_model_name
        best_model = self.arena.best_model

        if best_name == "Quantum Kernel SVM (Q-SVM)":
            probs = best_model.predict_proba(q_out["K_cross"])[0]
        elif self.arena.best_uses_quantum_features:
            X_in = np.hstack([fused["X_selected"], q_out["quantum_embeddings"]])
            probs = best_model.predict_proba(X_in)[0]
        else:
            probs = best_model.predict_proba(fused["X_selected"])[0]

        pd_prob = float(probs[1])
        hc_prob = float(probs[0])
        pred_class = 1 if pd_prob >= 0.5 else 0
        predicted_label = "Parkinson's Disease" if pred_class == 1 else "Healthy Control"
        confidence_score = round(max(pd_prob, hc_prob) * 100.0, 2)
        risk_percentage = round(pd_prob * 100.0, 2)
        risk_level = "High Risk" if risk_percentage >= 70 else "Moderate Risk" if risk_percentage >= 40 else "Low Risk"

        # Local SHAP explanation
        if self.arena.best_uses_quantum_features:
            x_explain = np.hstack([fused["X_selected"], q_out["quantum_embeddings"]])
        else:
            x_explain = fused["X_selected"]

        local_xai = self.explainer.explain_local_prediction(
            x_single=x_explain,
            predicted_label=predicted_label,
            risk_pct=risk_percentage,
        )

        # Modality readiness flags
        active_modalities = [
            name
            for name, payload in [
                ("Speech", speech_features),
                ("Handwriting", handwriting_features),
                ("Biomarkers", biomarker_features),
            ]
            if payload is not None
        ]

        return {
            "prediction": predicted_label,
            "prediction_code": pred_class,
            "confidence_score": confidence_score,
            "risk_percentage": risk_percentage,
            "risk_level": risk_level,
            "model_used": best_name,
            "active_modalities": active_modalities,
            "quantum_state": {
                "pauli_z_expectations": [round(float(v), 4) for v in q_out["pauli_z_expectations"][0]],
                "quantum_embeddings": [round(float(v), 4) for v in q_out["quantum_embeddings"][0]],
                "mean_cohort_fidelity": round(float(np.mean(q_out["K_cross"])), 4),
            },
            "explainability": local_xai,
        }
