"""
NeuroQ-XAI: Molecular Biomarker Engine
Module 3: Processing, imputation, scaling, and clinical reference flagging for Parkinson's molecular biomarkers
Handles: Alpha-Synuclein, Dopamine Markers (DaTscan SBR, HVA), Gene Expression (SNCA, LRRK2, DJ-1, PINK1, GBA), and Blood Biomarkers (NfL, IL-6, TNF-alpha, Uric Acid).
"""

import numpy as np
import pandas as pd
import io
from typing import Dict, Any, List, Union


class BiomarkerProcessor:
    """
    Bioinformatics clinical biomarker validator and preprocessor for neurodegenerative profiling.
    """

    # Clinically recognized reference baselines and typical healthy/PD ranges
    REFERENCE_RANGES = {
        "alpha_synuclein": {"unit": "pg/mL", "healthy_mean": 1850.0, "healthy_std": 350.0, "pd_mean": 1150.0, "pd_std": 280.0, "direction": "decreased_in_pd"},
        "dat_scan_sbr": {"unit": "ratio", "healthy_mean": 2.85, "healthy_std": 0.40, "pd_mean": 1.15, "pd_std": 0.35, "direction": "decreased_in_pd"},
        "dopamine_hva": {"unit": "ng/mL", "healthy_mean": 42.0, "healthy_std": 8.0, "pd_mean": 21.0, "pd_std": 6.5, "direction": "decreased_in_pd"},
        "snca_expression": {"unit": "relative mRNA", "healthy_mean": 1.0, "healthy_std": 0.20, "pd_mean": 2.40, "pd_std": 0.55, "direction": "elevated_in_pd"},
        "lrrk2_expression": {"unit": "relative mRNA", "healthy_mean": 1.0, "healthy_std": 0.18, "pd_mean": 2.10, "pd_std": 0.50, "direction": "elevated_in_pd"},
        "park7_dj1_expression": {"unit": "relative mRNA", "healthy_mean": 1.0, "healthy_std": 0.15, "pd_mean": 0.52, "pd_std": 0.18, "direction": "decreased_in_pd"},
        "pink1_expression": {"unit": "relative mRNA", "healthy_mean": 1.0, "healthy_std": 0.16, "pd_mean": 0.48, "pd_std": 0.15, "direction": "decreased_in_pd"},
        "gba_activity": {"unit": "nmol/hr/mg", "healthy_mean": 14.5, "healthy_std": 2.5, "pd_mean": 7.8, "pd_std": 2.2, "direction": "decreased_in_pd"},
        "nfl_serum": {"unit": "pg/mL", "healthy_mean": 11.2, "healthy_std": 3.0, "pd_mean": 28.5, "pd_std": 7.5, "direction": "elevated_in_pd"},
        "il6_cytokine": {"unit": "pg/mL", "healthy_mean": 1.8, "healthy_std": 0.6, "pd_mean": 5.4, "pd_std": 1.8, "direction": "elevated_in_pd"},
        "tnf_alpha": {"unit": "pg/mL", "healthy_mean": 4.5, "healthy_std": 1.1, "pd_mean": 10.8, "pd_std": 3.2, "direction": "elevated_in_pd"},
        "uric_acid": {"unit": "mg/dL", "healthy_mean": 5.8, "healthy_std": 0.9, "pd_mean": 3.4, "pd_std": 0.8, "direction": "decreased_in_pd"}
    }

    FEATURE_KEYS = list(REFERENCE_RANGES.keys())

    def __init__(self):
        # Establish standard means and scales for robust standardization: z = (x - mean) / std
        self.means = np.array([self.REFERENCE_RANGES[k]["healthy_mean"] for k in self.FEATURE_KEYS])
        self.stds = np.array([self.REFERENCE_RANGES[k]["healthy_std"] for k in self.FEATURE_KEYS])

    def parse_input(self, raw_input: Union[bytes, str, Dict[str, Any]]) -> Dict[str, float]:
        """
        Parses biomarker data from CSV bytes, CSV string, or JSON dictionary.
        """
        if isinstance(raw_input, bytes):
            try:
                # Try parsing as CSV
                df = pd.read_csv(io.BytesIO(raw_input))
                if len(df) > 0:
                    raw_dict = df.iloc[0].to_dict()
                else:
                    raise ValueError("CSV is empty.")
            except Exception:
                # Try parsing as JSON
                import json
                raw_dict = json.loads(raw_input.decode('utf-8'))
        elif isinstance(raw_input, str):
            try:
                df = pd.read_csv(io.StringIO(raw_input))
                raw_dict = df.iloc[0].to_dict()
            except Exception:
                import json
                raw_dict = json.loads(raw_input)
        elif isinstance(raw_input, dict):
            raw_dict = raw_input
        else:
            raise TypeError("Unsupported biomarker input format.")

        return self.clean_and_impute(raw_dict)

    def clean_and_impute(self, raw_dict: Dict[str, Any]) -> Dict[str, float]:
        """
        Cleans field keys, handles missing values via median imputation of population baselines,
        and clips biological outliers.
        """
        cleaned = {}
        # Normalize keys (lowercase, strip underscores/spaces)
        normalized_input = {str(k).strip().lower().replace(" ", "_"): v for k, v in raw_dict.items()}

        for key in self.FEATURE_KEYS:
            val = normalized_input.get(key)
            ref = self.REFERENCE_RANGES[key]
            
            # If missing or NaN or non-numeric, impute with midway population prior
            if val is None or val == "" or pd.isna(val):
                imputed_val = (ref["healthy_mean"] + ref["pd_mean"]) / 2.0
                cleaned[key] = float(imputed_val)
            else:
                try:
                    f_val = float(val)
                    # Biological boundary clipping (avoid negative biological values)
                    lower_bound = max(0.0, min(ref["healthy_mean"], ref["pd_mean"]) - 3 * max(ref["healthy_std"], ref["pd_std"]))
                    upper_bound = max(ref["healthy_mean"], ref["pd_mean"]) + 4 * max(ref["healthy_std"], ref["pd_std"])
                    cleaned[key] = float(np.clip(f_val, lower_bound, upper_bound))
                except (ValueError, TypeError):
                    cleaned[key] = float((ref["healthy_mean"] + ref["pd_mean"]) / 2.0)

        return cleaned

    def scale_features(self, values_dict: Dict[str, float]) -> np.ndarray:
        """
        Standardizes features against normative healthy baseline:
        z = (x - mu_healthy) / sigma_healthy
        """
        raw_vec = np.array([values_dict[k] for k in self.FEATURE_KEYS], dtype=np.float32)
        scaled_vec = (raw_vec - self.means) / np.maximum(self.stds, 1e-6)
        return scaled_vec

    def generate_clinical_flags(self, values_dict: Dict[str, float]) -> List[Dict[str, Any]]:
        """
        Evaluates each biomarker against clinical reference ranges and returns anomaly indicators.
        """
        flags = []
        for key in self.FEATURE_KEYS:
            val = values_dict[key]
            ref = self.REFERENCE_RANGES[key]
            healthy_m = ref["healthy_mean"]
            healthy_s = ref["healthy_std"]

            # Z-score relative to healthy population
            z = (val - healthy_m) / healthy_s

            is_pathological = False
            status = "NORMAL"

            if ref["direction"] == "decreased_in_pd":
                if z < -1.5:
                    is_pathological = True
                    status = "ABNORMALLY_LOW" if z < -2.5 else "BORDERLINE_LOW"
            elif ref["direction"] == "elevated_in_pd":
                if z > 1.5:
                    is_pathological = True
                    status = "ABNORMALLY_HIGH" if z > 2.5 else "BORDERLINE_HIGH"

            flags.append({
                "biomarker": key,
                "value": round(val, 2),
                "unit": ref["unit"],
                "healthy_reference": f"{round(healthy_m - 1.96*healthy_s, 2)} - {round(healthy_m + 1.96*healthy_s, 2)}",
                "status": status,
                "pathological_indicator": is_pathological,
                "z_score": round(float(z), 2)
            })

        return flags

    def process(self, raw_input: Union[bytes, str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Complete molecular biomarker pipeline:
        Input parsing -> Imputation & Cleaning -> Scaling -> Clinical range flagging -> Feature Dict
        """
        cleaned_values = self.parse_input(raw_input)
        scaled_vector = self.scale_features(cleaned_values)
        clinical_flags = self.generate_clinical_flags(cleaned_values)

        # Raw feature vector in order
        vector = [cleaned_values[k] for k in self.FEATURE_KEYS]

        return {
            "features": cleaned_values,
            "vector": vector,
            "scaled_vector": scaled_vector.tolist(),
            "clinical_flags": clinical_flags,
            "num_biomarkers": len(self.FEATURE_KEYS)
        }
