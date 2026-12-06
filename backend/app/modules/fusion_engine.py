"""
NeuroQ-XAI: Multimodal Feature Fusion Engine
Module 4: Early Fusion of Speech, Handwriting, and Molecular Biomarkers with Salient Feature Selection for Quantum Encoding.
"""

import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif, SelectKBest


class MultimodalFusionEngine:
    """
    Implements Early Fusion of multimodal patient vectors, tracks modality origins,
    and applies Mutual Information feature selection for Quantum state encoding.
    """

    def __init__(self, quantum_qubits: int = 6):
        self.quantum_qubits = quantum_qubits
        self.scaler = StandardScaler()
        self.selector = SelectKBest(score_func=mutual_info_classif, k=quantum_qubits)
        self.is_fitted = False

        # Predefined modality feature indices
        self.modality_slices = {
            "speech": (0, 24),
            "handwriting": (24, 38),
            "biomarker": (38, 50)
        }

        # Names of all 50 features in early fusion order
        self.feature_names = [
            # Speech (24)
            "f0_mean", "f0_std", "f0_min", "f0_max", "hnr",
            "jitter_local", "jitter_rap", "jitter_ppq5",
            "shimmer_local", "shimmer_apq3", "shimmer_apq5",
            "mfcc_1", "mfcc_2", "mfcc_3", "mfcc_4", "mfcc_5",
            "mfcc_6", "mfcc_7", "mfcc_8", "mfcc_9", "mfcc_10",
            "mfcc_11", "mfcc_12", "mfcc_13",
            # Handwriting (14)
            "stroke_width_mean", "stroke_width_std", "stroke_width_entropy",
            "pressure_mean", "pressure_std", "pressure_gradient",
            "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
            "compactness", "tremor_index", "spectral_entropy", "ink_coverage_ratio",
            # Biomarkers (12)
            "alpha_synuclein", "dat_scan_sbr", "dopamine_hva",
            "snca_expression", "lrrk2_expression", "park7_dj1_expression",
            "pink1_expression", "gba_activity", "nfl_serum",
            "il6_cytokine", "tnf_alpha", "uric_acid"
        ]

        # Initialize with normative reference baseline distribution
        self._init_baseline_fit()

    def _init_baseline_fit(self):
        np.random.seed(42)
        n = 100
        X_synth = np.zeros((n, 50), dtype=np.float32)
        # Healthy cohort (50)
        X_synth[:50, 0] = np.random.normal(150, 10, 50)     # f0_mean
        X_synth[:50, 4] = np.random.normal(22, 2, 50)       # hnr
        X_synth[:50, 5] = np.random.normal(0.004, 0.001, 50)# jitter_local
        X_synth[:50, 8] = np.random.normal(0.02, 0.005, 50) # shimmer_local
        X_synth[:50, 24] = np.random.normal(2.2, 0.3, 50)   # stroke_width_mean
        X_synth[:50, 35] = np.random.normal(1.2, 0.3, 50)   # tremor_index
        X_synth[:50, 38] = np.random.normal(1850, 200, 50)  # alpha_synuclein
        X_synth[:50, 39] = np.random.normal(2.85, 0.3, 50)  # dat_scan_sbr

        # PD cohort (50)
        X_synth[50:, 0] = np.random.normal(120, 15, 50)
        X_synth[50:, 4] = np.random.normal(10, 3, 50)
        X_synth[50:, 5] = np.random.normal(0.025, 0.008, 50)
        X_synth[50:, 8] = np.random.normal(0.09, 0.02, 50)
        X_synth[50:, 24] = np.random.normal(3.2, 0.6, 50)
        X_synth[50:, 35] = np.random.normal(4.5, 1.0, 50)
        X_synth[50:, 38] = np.random.normal(1000, 150, 50)
        X_synth[50:, 39] = np.random.normal(1.10, 0.25, 50)

        y_synth = np.array([0] * 50 + [1] * 50)
        self.fit(X_synth, y_synth)

    def concatenate_modalities(
        self,
        speech_vector: List[float],
        handwriting_vector: List[float],
        biomarker_vector: List[float]
    ) -> np.ndarray:
        """
        Concatenates the three modality vectors into an early fusion vector of shape (50,).
        """
        if len(speech_vector) != 24:
            # Pad or trim if needed
            speech_vector = (speech_vector + [0.0] * 24)[:24]
        if len(handwriting_vector) != 14:
            handwriting_vector = (handwriting_vector + [0.0] * 14)[:14]
        if len(biomarker_vector) != 12:
            biomarker_vector = (biomarker_vector + [0.0] * 12)[:12]

        fused = np.array(speech_vector + handwriting_vector + biomarker_vector, dtype=np.float32)
        return fused

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Fits standard scaler and Mutual Information feature selector on training data.
        """
        X_scaled = self.scaler.fit_transform(X_train)
        self.selector.fit(X_scaled, y_train)
        self.is_fitted = True

    def transform(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            X_scaled: Full 50-dimensional scaled vector (for Classical models and SHAP)
            X_quantum: Salient k-dimensional scaled vector (for ZZFeatureMap quantum encoding)
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)

        if self.is_fitted:
            X_scaled = self.scaler.transform(X)
            X_quantum = self.selector.transform(X_scaled)
        else:
            # Fallback simple normalization if called before training
            X_scaled = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-6)
            # Default top features from each modality (2 speech, 2 handwriting, 2 biomarkers)
            salient_indices = [5, 10, 24, 35, 38, 39]  # jitter_local, shimmer_apq5, stroke_width_mean, tremor_index, alpha_synuclein, dat_scan_sbr
            X_quantum = X_scaled[:, salient_indices]

        # Rescale X_quantum to [-pi, pi] for quantum angle rotation gates
        X_quantum_angles = np.pi * np.tanh(X_quantum)

        return X_scaled, X_quantum_angles

    def get_selected_quantum_feature_names(self) -> List[str]:
        """
        Returns the names of the top features selected for quantum encoding.
        """
        if self.is_fitted and hasattr(self.selector, 'get_support'):
            support = self.selector.get_support()
            return [self.feature_names[i] for i, val in enumerate(support) if val]
        else:
            return ["jitter_local", "shimmer_apq5", "stroke_width_mean", "tremor_index", "alpha_synuclein", "dat_scan_sbr"]

    def decompose_modality_contributions(self, feature_importances: np.ndarray) -> Dict[str, float]:
        """
        Given a 50-dimensional feature importance vector (e.g. from SHAP),
        aggregates the relative percentage contribution of each of the three modalities.
        """
        sp_start, sp_end = self.modality_slices["speech"]
        hw_start, hw_end = self.modality_slices["handwriting"]
        bio_start, bio_end = self.modality_slices["biomarker"]

        abs_imp = np.abs(feature_importances)
        speech_sum = float(np.sum(abs_imp[sp_start:sp_end]))
        hw_sum = float(np.sum(abs_imp[hw_start:hw_end]))
        bio_sum = float(np.sum(abs_imp[bio_start:bio_end]))

        total = speech_sum + hw_sum + bio_sum
        if total == 0:
            return {"speech_pct": 33.33, "handwriting_pct": 33.33, "biomarker_pct": 33.34}

        return {
            "speech_pct": round((speech_sum / total) * 100.0, 2),
            "handwriting_pct": round((hw_sum / total) * 100.0, 2),
            "biomarker_pct": round((bio_sum / total) * 100.0, 2)
        }
