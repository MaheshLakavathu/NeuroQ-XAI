"""Public Dataset Catalog and Loaders for NeuroQ-XAI.

Provides verified references and download links for:
1. UCI Parkinson's Disease Dataset (Speech)
2. Kaggle Parkinson's Drawings Dataset (Handwriting)
3. NCBI GEO Parkinson's Biomarker Datasets (Molecular / Gene Expression)
"""

from typing import Dict, List
from pathlib import Path
import pandas as pd

DATASET_SOURCES: List[Dict[str, object]] = [
    {
        "id": "uci_parkinsons_speech",
        "modality": "Speech",
        "name": "UCI Parkinson's Disease Dataset (Oxford)",
        "url": "https://archive.ics.uci.edu/dataset/174/parkinsons",
        "direct_csv_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data",
        "secondary_urls": [
            "https://archive.ics.uci.edu/dataset/301/parkinson+speech+dataset+with+multiple+types+of+sound+recordings",
            "https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification",
        ],
        "description": (
            "Biomedical voice measurements from 31 individuals (23 with Parkinson's disease). "
            "Includes MDVP:Fo(Hz), Jitter(%), Shimmer(dB), NHR, HNR, RPDE, DFA, and PPE."
        ),
        "samples": "195 sustained vowel phonations",
        "license": "CC BY 4.0 (UCI ML Repository)",
    },
    {
        "id": "kaggle_parkinsons_handwriting",
        "modality": "Handwriting",
        "name": "Kaggle Parkinson's Drawings (Spiral & Wave Dataset)",
        "url": "https://www.kaggle.com/datasets/kmader/parkinsons-drawings",
        "secondary_urls": [
            "https://www.kaggle.com/datasets/vikramamin/parkinson-disease-spiral-drawings",
        ],
        "description": (
            "Archimedes spiral and wave handwriting drawings collected from healthy controls and "
            "Parkinson's patients to capture micrographia, tremor oscillations, and stroke irregularity."
        ),
        "samples": "204 spiral & wave images (healthy vs parkinson)",
        "license": "Kaggle Community / Academic Research",
    },
    {
        "id": "geo_parkinsons_biomarkers",
        "modality": "Biomarkers",
        "name": "NCBI GEO Whole-Blood Parkinson's Biomarker Cohorts (GSE6613 & GSE99039)",
        "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE6613",
        "secondary_urls": [
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE99039",
        ],
        "description": (
            "Peripheral blood transcriptomic and molecular biomarker datasets capturing SNCA "
            "(Alpha-Synuclein), LRRK2, PARK7, PINK1 expression, dopamine pathway markers, "
            "and systemic neuro-inflammatory blood markers."
        ),
        "samples": "GSE6613 (105 subjects) / GSE99039 (486+ subjects)",
        "license": "Public Domain (NCBI / NIH GEO)",
    },
]


def get_dataset_catalog() -> List[Dict[str, object]]:
    """Return structured metadata and download links for all three modalities."""
    return DATASET_SOURCES


def load_uci_speech_csv(csv_path: Path) -> pd.DataFrame:
    """Load and standardize a local UCI parkinsons.data CSV file if downloaded by the user."""
    df = pd.read_csv(csv_path)
    rename_map = {
        "MDVP:Fo(Hz)": "speech_f0_mean",
        "MDVP:Flo(Hz)": "speech_f0_min",
        "MDVP:Fhi(Hz)": "speech_f0_max",
        "MDVP:Jitter(%)": "speech_jitter_local",
        "MDVP:RAP": "speech_jitter_rap",
        "MDVP:Shimmer": "speech_shimmer_local",
        "Shimmer:APQ3": "speech_shimmer_apq3",
        "HNR": "speech_hnr_db",
        "status": "label",
    }
    return df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
