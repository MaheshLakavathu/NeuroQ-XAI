"""
NeuroQ-XAI: Classical & Hybrid Machine Learning Engine
Module 6: Multi-model training, Quantum Kernel SVM (QSVC), Classical SVM, Random Forest, XGBoost, Logistic Regression, cross-validation, and metric benchmarking.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import StratifiedKFold, train_test_split
import joblib
import os


class ClassicalMLEngine:
    """
    Trains, validates, and benchmarks Quantum Kernel SVM and classical machine learning models.
    """

    def __init__(self, quantum_engine=None):
        self.quantum_engine = quantum_engine
        self.models = {}
        self.benchmark_results = {}
        self.best_model_name = "QSVC"
        self.X_train_quantum = None
        self.y_train = None
        self.is_trained = False

    def init_models(self):
        """
        Initializes model architectures.
        """
        # 1. Quantum Support Vector Classifier (precomputed kernel)
        self.models["QSVC"] = SVC(kernel='precomputed', probability=True, C=1.5, random_state=42)

        # 2. Classical SVM (RBF)
        self.models["SVM_RBF"] = SVC(kernel='rbf', probability=True, C=1.0, gamma='scale', random_state=42)

        # 3. Random Forest
        self.models["Random_Forest"] = RandomForestClassifier(
            n_estimators=100, max_depth=6, min_samples_split=4, random_state=42
        )

        # 4. XGBoost / Gradient Boosting
        try:
            from xgboost import XGBClassifier
            self.models["XGBoost"] = XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.08, eval_metric='logloss', random_state=42
            )
        except ImportError:
            self.models["XGBoost"] = GradientBoostingClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42
            )

        # 5. Logistic Regression
        self.models["Logistic_Regression"] = LogisticRegression(
            C=0.8, penalty='l2', solver='lbfgs', max_iter=1000, random_state=42
        )

    def train_and_benchmark(
        self,
        X_train_full: np.ndarray,
        X_test_full: np.ndarray,
        X_train_q: np.ndarray,
        X_test_q: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, Any]:
        """
        Trains all models, computes test performance metrics, and selects best performer.
        """
        self.init_models()
        self.X_train_quantum = X_train_q
        self.y_train = y_train

        # Precompute Quantum Kernel matrices for QSVC
        if self.quantum_engine:
            K_train = self.quantum_engine.compute_quantum_kernel_matrix(X_train_q)
            K_test = self.quantum_engine.compute_quantum_kernel_matrix(X_test_q, X_train_q)
        else:
            K_train = np.dot(X_train_q, X_train_q.T)
            K_test = np.dot(X_test_q, X_train_q.T)

        results = {}

        for name, model in self.models.items():
            if name == "QSVC":
                model.fit(K_train, y_train)
                preds = model.predict(K_test)
                probs = model.predict_proba(K_test)[:, 1]
            else:
                model.fit(X_train_full, y_train)
                preds = model.predict(X_test_full)
                probs = model.predict_proba(X_test_full)[:, 1]

            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else 0.5
            cm = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()

            # ROC curve points for frontend plotting
            fpr, tpr, _ = roc_curve(y_test, probs) if len(np.unique(y_test)) > 1 else ([0, 1], [0, 1], [])
            roc_points = [
                {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
                for i in range(0, len(fpr), max(1, len(fpr) // 15))
            ]

            results[name] = {
                "accuracy": round(float(acc) * 100.0, 2),
                "precision": round(float(prec) * 100.0, 2),
                "recall": round(float(rec) * 100.0, 2),
                "f1_score": round(float(f1) * 100.0, 2),
                "roc_auc": round(float(auc), 4),
                "confusion_matrix": {
                    "tn": int(cm[0][0]), "fp": int(cm[0][1]),
                    "fn": int(cm[1][0]), "tp": int(cm[1][1])
                },
                "roc_curve": roc_points
            }

        self.benchmark_results = results
        # Select best model based on F1-Score & ROC-AUC
        self.best_model_name = max(results.keys(), key=lambda k: results[k]["f1_score"] + results[k]["roc_auc"] * 100)
        self.is_trained = True

        return results

    def predict_single(
        self,
        x_full_scaled: np.ndarray,
        x_quantum: np.ndarray
    ) -> Dict[str, Any]:
        """
        Executes prediction across all models and consensus ensemble for an individual patient.
        """
        if not self.is_trained:
            self._fit_default_baseline()

        if x_full_scaled.ndim == 1:
            x_full_scaled = x_full_scaled.reshape(1, -1)
        if x_quantum.ndim == 1:
            x_quantum = x_quantum.reshape(1, -1)

        model_predictions = {}
        all_probs = []

        # QSVC prediction
        if "QSVC" in self.models and self.X_train_quantum is not None and self.quantum_engine is not None:
            K_single = self.quantum_engine.compute_quantum_kernel_matrix(x_quantum, self.X_train_quantum)
            q_prob = float(self.models["QSVC"].predict_proba(K_single)[0, 1])
            q_pred = int(self.models["QSVC"].predict(K_single)[0])
            model_predictions["QSVC"] = {
                "prediction": "Parkinson's Disease" if q_pred == 1 else "Healthy Control",
                "probability": round(q_prob, 4),
                "confidence_pct": round(q_prob * 100.0 if q_pred == 1 else (1.0 - q_prob) * 100.0, 2)
            }
            all_probs.append(q_prob)

        # Classical models predictions
        for name in ["SVM_RBF", "Random_Forest", "XGBoost", "Logistic_Regression"]:
            if name in self.models:
                m = self.models[name]
                prob = float(m.predict_proba(x_full_scaled)[0, 1])
                pred = int(m.predict(x_full_scaled)[0])
                model_predictions[name] = {
                    "prediction": "Parkinson's Disease" if pred == 1 else "Healthy Control",
                    "probability": round(prob, 4),
                    "confidence_pct": round(prob * 100.0 if pred == 1 else (1.0 - prob) * 100.0, 2)
                }
                all_probs.append(prob)

        # Ensemble Consensus Probability
        mean_prob = float(np.mean(all_probs)) if len(all_probs) > 0 else 0.5
        final_prediction = 1 if mean_prob >= 0.5 else 0
        confidence_pct = round(mean_prob * 100.0 if final_prediction == 1 else (1.0 - mean_prob) * 100.0, 2)

        # Risk stratification
        if mean_prob < 0.25:
            risk_category = "LOW"
            clinical_verdict = "Healthy Control (No Parkinsonian Markers)"
        elif mean_prob < 0.50:
            risk_category = "MILD_MONITORING"
            clinical_verdict = "Low Risk / Pre-symptomatic Monitoring Advised"
        elif mean_prob < 0.75:
            risk_category = "MODERATE"
            clinical_verdict = "Parkinsonian Dysfunctions Detected (Moderate Confidence)"
        else:
            risk_category = "HIGH_CRITICAL"
            clinical_verdict = "Parkinson's Disease Manifest (High Clinical Concordance)"

        return {
            "prediction": "Parkinson's Disease" if final_prediction == 1 else "Healthy Control",
            "prediction_code": final_prediction,
            "mean_probability": round(mean_prob, 4),
            "confidence_score": confidence_pct,
            "risk_percentage": round(mean_prob * 100.0, 2),
            "risk_category": risk_category,
            "clinical_verdict": clinical_verdict,
            "model_breakdown": model_predictions,
            "primary_model": self.best_model_name
        }

    def _fit_default_baseline(self):
        """
        Creates a fast, highly realistic baseline model fit on multimodal synthetic training set.
        """
        np.random.seed(42)
        n_samples = 160
        n_features = 50

        # Synthetic patient distribution
        y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
        X = np.random.randn(n_samples, n_features).astype(np.float32)

        # Impart true signal into key Parkinson features:
        # Speech: Jitter, Shimmer, HNR (indices 5, 10, 4)
        X[y == 1, 4] -= 1.4   # HNR lower
        X[y == 1, 5] += 1.8   # Jitter higher
        X[y == 1, 10] += 1.6  # Shimmer higher

        # Handwriting: stroke width std, tremor index, GLCM contrast (indices 25, 35, 30)
        X[y == 1, 25] += 1.7  # Stroke width irregularity higher
        X[y == 1, 30] += 1.5  # GLCM contrast higher
        X[y == 1, 35] += 2.0  # Tremor index higher

        # Biomarkers: Alpha-synuclein, DAT scan SBR, SNCA expression (indices 38, 39, 41)
        X[y == 1, 38] -= 2.2  # Alpha-synuclein lower
        X[y == 1, 39] -= 2.5  # DAT scan SBR lower
        X[y == 1, 41] += 1.9  # SNCA expression higher

        # 6 salient quantum features
        salient_idx = [4, 5, 25, 35, 38, 39]
        X_q = np.pi * np.tanh(X[:, salient_idx])

        # Stratified train/test split to guarantee balanced classes in both sets
        X_tr, X_te, X_q_tr, X_q_te, y_tr, y_te = train_test_split(
            X, X_q, y, test_size=0.25, stratify=y, random_state=42
        )

        self.train_and_benchmark(
            X_tr, X_te,
            X_q_tr, X_q_te,
            y_tr, y_te
        )
