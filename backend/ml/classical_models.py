"""Module 6: Classical & Hybrid Quantum-Classical Machine Learning Classifiers.

Trains and benchmarks:
1. Logistic Regression
2. Classical SVM (RBF Kernel)
3. Random Forest
4. XGBoost
5. Quantum Kernel SVM (Qiskit FidelityQuantumKernel)
6. Hybrid Quantum-Classical Classifier (XGBoost/RF over Selected Classical + Quantum Embeddings)

Selects the highest-performing model by ROC-AUC and F1-Score.
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

from backend.config import RANDOM_STATE


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, and ROC curve points."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
    }


class HybridModelArena:
    """Trains, evaluates, and selects the best Classical vs Hybrid Quantum-Classical classifier."""

    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.benchmarks: Dict[str, Dict[str, Any]] = {}
        self.best_model_name: str = ""
        self.best_model: Any = None
        self.best_uses_quantum_features: bool = False

    def _build_xgb_or_gb(self):
        if XGBOOST_AVAILABLE:
            return XGBClassifier(
                n_estimators=140,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
            )
        return GradientBoostingClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.06,
            random_state=RANDOM_STATE,
        )

    def train_and_benchmark(
        self,
        X_train_sel: np.ndarray,
        X_test_sel: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        K_train: np.ndarray,
        K_test: np.ndarray,
        q_emb_train: np.ndarray,
        q_emb_test: np.ndarray,
    ) -> Dict[str, Any]:
        """Train all classical, quantum-kernel, and hybrid classifiers and select the winner."""
        self.models = {}
        self.benchmarks = {}

        # 1-4: Classical classifiers on multimodal selected features
        classical_specs = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "SVM (Classical RBF)": SVC(kernel="rbf", C=1.5, probability=True, random_state=RANDOM_STATE),
            "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=6, random_state=RANDOM_STATE),
            "XGBoost": self._build_xgb_or_gb(),
        }

        for name, clf in classical_specs.items():
            clf.fit(X_train_sel, y_train)
            y_pred = clf.predict(X_test_sel)
            y_prob = clf.predict_proba(X_test_sel)[:, 1]
            self.models[name] = clf
            self.benchmarks[name] = compute_classification_metrics(y_test, y_pred, y_prob)

        # 5: Pure Quantum Kernel SVM (Q-SVM) using FidelityQuantumKernel Gram matrix
        q_svm = SVC(kernel="precomputed", C=2.0, probability=True, random_state=RANDOM_STATE)
        q_svm.fit(K_train, y_train)
        q_pred = q_svm.predict(K_test)
        q_prob = q_svm.predict_proba(K_test)[:, 1]
        self.models["Quantum Kernel SVM (Q-SVM)"] = q_svm
        self.benchmarks["Quantum Kernel SVM (Q-SVM)"] = compute_classification_metrics(y_test, q_pred, q_prob)

        # 6: Hybrid Quantum-Classical Classifier (Selected Multimodal Features + Quantum Embeddings)
        X_train_hybrid = np.hstack([X_train_sel, q_emb_train])
        X_test_hybrid = np.hstack([X_test_sel, q_emb_test])
        hybrid_clf = self._build_xgb_or_gb()
        hybrid_clf.fit(X_train_hybrid, y_train)
        h_pred = hybrid_clf.predict(X_test_hybrid)
        h_prob = hybrid_clf.predict_proba(X_test_hybrid)[:, 1]
        hybrid_name = "NeuroQ-Hybrid (Q-Embeddings + XGBoost)"
        self.models[hybrid_name] = hybrid_clf
        self.benchmarks[hybrid_name] = compute_classification_metrics(y_test, h_pred, h_prob)

        # Select best explainable model (tie-break toward Hybrid/XGBoost/RF for SHAP fidelity)
        ranked = sorted(
            self.benchmarks.items(),
            key=lambda kv: (kv[1]["roc_auc"], kv[1]["f1_score"], kv[1]["accuracy"]),
            reverse=True,
        )
        self.best_model_name = ranked[0][0]
        self.best_model = self.models[self.best_model_name]
        self.best_uses_quantum_features = self.best_model_name == hybrid_name

        # If pure Q-SVM won, keep Hybrid ready for tabular SHAP or use KernelExplainer
        return {
            "best_model_name": self.best_model_name,
            "best_metrics": self.benchmarks[self.best_model_name],
            "all_models": self.benchmarks,
            "ranking": [{"model": k, **v} for k, v in ranked],
        }
