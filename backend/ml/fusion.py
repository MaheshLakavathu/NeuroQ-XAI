"""Module 4: Multimodal Feature Fusion & Feature Selection.

Combines Speech + Handwriting + Molecular Biomarker vectors into a single
unified feature vector via Early Fusion, applies Mutual Information feature
selection, scales features into [0, pi] for Qiskit ZZFeatureMap encoding, and
optionally trains a TensorFlow/Keras latent fusion encoder.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import StandardScaler, MinMaxScaler

try:
    import tensorflow as tf
except ImportError:  # pragma: no cover
    tf = None

from backend.config import (
    SPEECH_FEATURES,
    HANDWRITING_FEATURES,
    BIOMARKER_FEATURES,
    ALL_MULTIMODAL_FEATURES,
    FEATURE_MODALITY_MAP,
    DEFAULT_QUBITS,
    RANDOM_STATE,
)


class MultimodalFusionEngine:
    """Performs Early Fusion, Mutual Information feature selection, and optional TF encoding."""

    def __init__(self, n_selected_features: int = DEFAULT_QUBITS, use_tf_encoder: bool = True):
        self.n_selected_features = n_selected_features
        self.use_tf_encoder = use_tf_encoder
        self.scaler = StandardScaler()
        self.quantum_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
        self.selector = SelectKBest(score_func=mutual_info_classif, k=n_selected_features)
        self.selected_feature_names: List[str] = []
        self.feature_scores: Dict[str, float] = {}
        self.tf_encoder: Optional[Any] = None
        self.is_fitted = False

    @staticmethod
    def fuse_dictionaries(
        speech_feats: Optional[Dict[str, float]] = None,
        hw_feats: Optional[Dict[str, float]] = None,
        bio_feats: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """Concatenate modality feature dictionaries into a unified ordered vector."""
        merged: Dict[str, float] = {}
        if speech_feats:
            merged.update(speech_feats)
        if hw_feats:
            merged.update(hw_feats)
        if bio_feats:
            merged.update(bio_feats)

        # Clinical baseline medians for any omitted modality during partial screening
        defaults = {
            "speech_f0_mean": 152.0, "speech_f0_min": 125.0, "speech_f0_max": 185.0,
            "speech_jitter_local": 0.009, "speech_jitter_rap": 0.005,
            "speech_shimmer_local": 0.048, "speech_shimmer_apq3": 0.025,
            "speech_hnr_db": 19.5, "speech_mfcc_1_mean": -205.0,
            "speech_mfcc_2_mean": 96.0, "speech_mfcc_3_mean": -12.0,
            "speech_mfcc_4_mean": 19.5, "speech_mfcc_1_std": 27.0, "speech_mfcc_2_std": 20.0,
            "hw_stroke_width_mean": 3.1, "hw_stroke_width_std": 0.72,
            "hw_writing_pressure_mean": 0.70, "hw_writing_pressure_std": 0.11,
            "hw_texture_contrast": 24.5, "hw_texture_homogeneity": 0.86,
            "hw_texture_energy": 0.68, "hw_gradient_entropy": 2.65,
            "hw_shape_tortuosity": 1.28, "hw_hu_moment_1": 0.27,
            "hw_hu_moment_2": 0.065, "hw_contour_density": 0.12,
            "bio_alpha_synuclein_pg_ml": 1170.0, "bio_dopamine_ng_ml": 22.8,
            "bio_homovanillic_acid": 11.0, "bio_dat_binding_ratio": 2.01,
            "bio_snca_gene_expr": 7.5, "bio_lrrk2_gene_expr": 7.0,
            "bio_park7_gene_expr": 6.2, "bio_pink1_gene_expr": 5.9,
            "bio_crp_mg_l": 3.6, "bio_uric_acid_mg_dl": 4.8,
            "bio_nfl_pg_ml": 23.8, "bio_il6_pg_ml": 4.4,
        }

        vec = [float(merged.get(col, defaults[col])) for col in ALL_MULTIMODAL_FEATURES]
        return np.array(vec, dtype=np.float64)

    def _fit_tf_encoder(self, X_scaled: np.ndarray, y: np.ndarray) -> None:
        """Train a compact TensorFlow/Keras supervised bottleneck fusion encoder."""
        if tf is None or not self.use_tf_encoder:
            return
        tf.keras.utils.set_random_seed(RANDOM_STATE)
        inp = tf.keras.Input(shape=(X_scaled.shape[1],), name="multimodal_input")
        h = tf.keras.layers.Dense(24, activation="relu")(inp)
        h = tf.keras.layers.Dropout(0.15)(h)
        latent = tf.keras.layers.Dense(self.n_selected_features, activation="tanh", name="latent_fusion")(h)
        out = tf.keras.layers.Dense(1, activation="sigmoid")(latent)
        full_model = tf.keras.Model(inputs=inp, outputs=out)
        full_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
            loss="binary_crossentropy",
        )
        full_model.fit(X_scaled, y, epochs=25, batch_size=32, verbose=0)
        self.tf_encoder = tf.keras.Model(inputs=inp, outputs=latent)

    def fit_transform(self, X_df: pd.DataFrame, y: np.ndarray) -> Dict[str, Any]:
        """Fit scalers and Mutual Information feature selector on multimodal dataframe."""
        X_ordered = X_df[ALL_MULTIMODAL_FEATURES].values.astype(np.float64)
        X_scaled = self.scaler.fit_transform(X_ordered)

        self.selector = SelectKBest(
            score_func=lambda X, target: mutual_info_classif(X, target, random_state=RANDOM_STATE),
            k=min(self.n_selected_features, X_scaled.shape[1]),
        )
        X_selected = self.selector.fit_transform(X_scaled, y)
        mask = self.selector.get_support()
        self.selected_feature_names = [f for f, keep in zip(ALL_MULTIMODAL_FEATURES, mask) if keep]

        scores = self.selector.scores_ if self.selector.scores_ is not None else np.zeros(len(ALL_MULTIMODAL_FEATURES))
        self.feature_scores = {
            f: round(float(s), 4) for f, s in zip(ALL_MULTIMODAL_FEATURES, scores)
        }

        X_quantum = self.quantum_scaler.fit_transform(X_selected)
        self._fit_tf_encoder(X_scaled, y)
        self.is_fitted = True

        return {
            "X_fused_scaled": X_scaled,
            "X_selected": X_selected,
            "X_quantum": X_quantum,
            "selected_features": self.selected_feature_names,
            "tf_latent": self.tf_encoder.predict(X_scaled, verbose=0) if self.tf_encoder is not None else None,
        }

    def transform(self, X: np.ndarray) -> Dict[str, Any]:
        """Transform new multimodal sample(s) using fitted fusion & selection pipeline."""
        if not self.is_fitted:
            raise RuntimeError("MultimodalFusionEngine must be fitted before transform().")
        arr = np.atleast_2d(X).astype(np.float64)
        X_scaled = self.scaler.transform(arr)
        X_selected = self.selector.transform(X_scaled)
        X_quantum = np.clip(self.quantum_scaler.transform(X_selected), 0.0, np.pi)
        return {
            "X_fused_scaled": X_scaled,
            "X_selected": X_selected,
            "X_quantum": X_quantum,
            "tf_latent": self.tf_encoder.predict(X_scaled, verbose=0) if self.tf_encoder is not None else None,
        }

    def get_fusion_summary(self) -> Dict[str, Any]:
        """Return feature counts, selected features, and modality coverage."""
        modality_counts = {"Speech": 0, "Handwriting": 0, "Biomarkers": 0}
        for feat in self.selected_feature_names:
            mod = FEATURE_MODALITY_MAP.get(feat, "Other")
            if mod in modality_counts:
                modality_counts[mod] += 1

        top_ranked = sorted(self.feature_scores.items(), key=lambda x: x[1], reverse=True)[:12]
        return {
            "fusion_strategy": "Early Multimodal Concatenation + Mutual Information Selection",
            "total_input_features": len(ALL_MULTIMODAL_FEATURES),
            "modality_dimensions": {
                "Speech": len(SPEECH_FEATURES),
                "Handwriting": len(HANDWRITING_FEATURES),
                "Biomarkers": len(BIOMARKER_FEATURES),
            },
            "selected_qubit_features": self.selected_feature_names,
            "selected_modality_counts": modality_counts,
            "top_mutual_info_features": [
                {"feature": k, "modality": FEATURE_MODALITY_MAP.get(k, "Unknown"), "mi_score": v}
                for k, v in top_ranked
            ],
            "tensorflow_encoder_active": self.tf_encoder is not None,
        }
