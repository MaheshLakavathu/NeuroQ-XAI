"""Module 3: Molecular Biomarker Analysis for Parkinson's Disease Detection.

Includes:
- Alpha-Synuclein (bio_alpha_synuclein_pg_ml)
- Dopamine Markers (bio_dopamine_ng_ml, bio_homovanillic_acid, bio_dat_binding_ratio)
- Gene Expression Features (SNCA, LRRK2, PARK7, PINK1)
- Blood Biomarkers (CRP, Uric Acid, Neurofilament Light Chain NfL, IL-6)

Performs:
- Data Cleaning (deduplication, type coercion, IQR outlier winsorization)
- Missing Value Handling (median imputation)
- Feature Scaling (StandardScaler)
"""

from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from backend.config import BIOMARKER_FEATURES


class BiomarkerAnalyzer:
    """Cleans, imputes, scales, and summarizes molecular & blood biomarker tables."""

    def __init__(self):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align user CSV column aliases onto canonical BIOMARKER_FEATURES."""
        alias_map = {
            "alpha_synuclein": "bio_alpha_synuclein_pg_ml",
            "alpha_synuclein_pg_ml": "bio_alpha_synuclein_pg_ml",
            "dopamine": "bio_dopamine_ng_ml",
            "dopamine_ng_ml": "bio_dopamine_ng_ml",
            "homovanillic_acid": "bio_homovanillic_acid",
            "dat_binding_ratio": "bio_dat_binding_ratio",
            "snca": "bio_snca_gene_expr",
            "snca_gene_expr": "bio_snca_gene_expr",
            "lrrk2": "bio_lrrk2_gene_expr",
            "lrrk2_gene_expr": "bio_lrrk2_gene_expr",
            "park7": "bio_park7_gene_expr",
            "park7_gene_expr": "bio_park7_gene_expr",
            "pink1": "bio_pink1_gene_expr",
            "pink1_gene_expr": "bio_pink1_gene_expr",
            "crp": "bio_crp_mg_l",
            "crp_mg_l": "bio_crp_mg_l",
            "uric_acid": "bio_uric_acid_mg_dl",
            "uric_acid_mg_dl": "bio_uric_acid_mg_dl",
            "nfl": "bio_nfl_pg_ml",
            "nfl_pg_ml": "bio_nfl_pg_ml",
            "il6": "bio_il6_pg_ml",
            "il6_pg_ml": "bio_il6_pg_ml",
        }
        renamed = df.rename(columns={c: alias_map.get(c.lower().strip(), c) for c in df.columns})
        for col in BIOMARKER_FEATURES:
            if col not in renamed.columns:
                renamed[col] = np.nan
        return renamed

    def clean_and_preprocess(self, df_raw: pd.DataFrame, fit: bool = False) -> Dict[str, Any]:
        """Execute deduplication, IQR outlier clipping, median imputation, and scaling."""
        initial_rows = int(len(df_raw))
        df = df_raw.drop_duplicates().copy()
        duplicates_removed = initial_rows - int(len(df))

        df = self._standardize_columns(df)
        feature_df = df[BIOMARKER_FEATURES].apply(pd.to_numeric, errors="coerce")

        missing_before = int(feature_df.isna().sum().sum())
        missing_per_col = {col: int(feature_df[col].isna().sum()) for col in BIOMARKER_FEATURES}

        # IQR clipping for numeric stability before imputation
        outliers_clipped = 0
        for col in BIOMARKER_FEATURES:
            series = feature_df[col].dropna()
            if len(series) >= 8:
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    low, high = q1 - 2.5 * iqr, q3 + 2.5 * iqr
                    clipped_mask = (feature_df[col] < low) | (feature_df[col] > high)
                    outliers_clipped += int(clipped_mask.sum())
                    feature_df[col] = feature_df[col].clip(lower=low, upper=high)

        # Fallback medians if an entire column is missing in a single-row upload
        clinical_defaults = {
            "bio_alpha_synuclein_pg_ml": 1150.0,
            "bio_dopamine_ng_ml": 22.0,
            "bio_homovanillic_acid": 11.0,
            "bio_dat_binding_ratio": 2.0,
            "bio_snca_gene_expr": 7.4,
            "bio_lrrk2_gene_expr": 6.9,
            "bio_park7_gene_expr": 6.2,
            "bio_pink1_gene_expr": 5.9,
            "bio_crp_mg_l": 3.5,
            "bio_uric_acid_mg_dl": 4.8,
            "bio_nfl_pg_ml": 23.0,
            "bio_il6_pg_ml": 4.2,
        }
        for col, default_val in clinical_defaults.items():
            if feature_df[col].isna().all():
                feature_df[col] = default_val

        if fit or not self.is_fitted:
            imputed = self.imputer.fit_transform(feature_df.values)
            scaled = self.scaler.fit_transform(imputed)
            self.is_fitted = True
        else:
            imputed = self.imputer.transform(feature_df.values)
            scaled = self.scaler.transform(imputed)

        clean_df = pd.DataFrame(imputed, columns=BIOMARKER_FEATURES)
        scaled_df = pd.DataFrame(scaled, columns=BIOMARKER_FEATURES)

        return {
            "clean_df": clean_df,
            "scaled_df": scaled_df,
            "labels": df["label"].tolist() if "label" in df.columns else None,
            "summary": {
                "rows_analyzed": int(len(clean_df)),
                "duplicates_removed": duplicates_removed,
                "missing_values_imputed": missing_before,
                "outliers_clipped": outliers_clipped,
                "missing_per_column": missing_per_col,
            },
        }

    def analyze_csv(self, csv_path: Path, row_index: int = 0) -> Dict[str, Any]:
        """Analyze a biomarker CSV file and return dataset statistics + selected patient profile."""
        df_raw = pd.read_csv(csv_path)
        res = self.clean_and_preprocess(df_raw, fit=not self.is_fitted)
        clean_df: pd.DataFrame = res["clean_df"]
        scaled_df: pd.DataFrame = res["scaled_df"]

        stats: List[Dict[str, Any]] = []
        for col in BIOMARKER_FEATURES:
            s = clean_df[col]
            group = (
                "Alpha-Synuclein"
                if "alpha_synuclein" in col
                else "Dopamine Marker"
                if any(k in col for k in ("dopamine", "homovanillic", "dat_"))
                else "Gene Expression"
                if "gene_expr" in col
                else "Blood Biomarker"
            )
            stats.append(
                {
                    "feature": col,
                    "group": group,
                    "mean": round(float(s.mean()), 3),
                    "std": round(float(s.std(ddof=0)), 3),
                    "min": round(float(s.min()), 3),
                    "max": round(float(s.max()), 3),
                    "median": round(float(s.median()), 3),
                }
            )

        safe_idx = min(max(row_index, 0), len(clean_df) - 1)
        patient_features = {
            col: round(float(clean_df.iloc[safe_idx][col]), 4) for col in BIOMARKER_FEATURES
        }
        patient_scaled = {
            col: round(float(scaled_df.iloc[safe_idx][col]), 4) for col in BIOMARKER_FEATURES
        }

        return {
            "modality": "Biomarkers",
            "cleaning_summary": res["summary"],
            "statistics": stats,
            "selected_row_index": safe_idx,
            "features": patient_features,
            "normalized_features": patient_scaled,
        }
