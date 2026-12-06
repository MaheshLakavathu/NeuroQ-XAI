"""Central configuration, palette, and paths for NeuroQ-XAI."""

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
DATA_DIR = BACKEND_DIR / "data" / "generated"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODELS_DIR = ARTIFACTS_DIR / "models"

for _d in (DATA_DIR, ARTIFACTS_DIR, PLOTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Official Project Color Palette
PALETTE = {
    "primary": "#315C4C",     # Deep Sage / Forest Green
    "accent": "#F2A7B5",      # Soft Rose Pink
    "background": "#FFF7E8",  # Warm Cream
    "dark_text": "#1E3A30",
    "muted": "#6E8B7F",
    "grid": "#E6DEC8",
}

# Modality feature schemas (canonical ordering)
SPEECH_FEATURES = [
    "speech_f0_mean",
    "speech_f0_min",
    "speech_f0_max",
    "speech_jitter_local",
    "speech_jitter_rap",
    "speech_shimmer_local",
    "speech_shimmer_apq3",
    "speech_hnr_db",
    "speech_mfcc_1_mean",
    "speech_mfcc_2_mean",
    "speech_mfcc_3_mean",
    "speech_mfcc_4_mean",
    "speech_mfcc_1_std",
    "speech_mfcc_2_std",
]

HANDWRITING_FEATURES = [
    "hw_stroke_width_mean",
    "hw_stroke_width_std",
    "hw_writing_pressure_mean",
    "hw_writing_pressure_std",
    "hw_texture_contrast",
    "hw_texture_homogeneity",
    "hw_texture_energy",
    "hw_gradient_entropy",
    "hw_shape_tortuosity",
    "hw_hu_moment_1",
    "hw_hu_moment_2",
    "hw_contour_density",
]

BIOMARKER_FEATURES = [
    "bio_alpha_synuclein_pg_ml",
    "bio_dopamine_ng_ml",
    "bio_homovanillic_acid",
    "bio_dat_binding_ratio",
    "bio_snca_gene_expr",
    "bio_lrrk2_gene_expr",
    "bio_park7_gene_expr",
    "bio_pink1_gene_expr",
    "bio_crp_mg_l",
    "bio_uric_acid_mg_dl",
    "bio_nfl_pg_ml",
    "bio_il6_pg_ml",
]

ALL_MULTIMODAL_FEATURES = SPEECH_FEATURES + HANDWRITING_FEATURES + BIOMARKER_FEATURES

FEATURE_MODALITY_MAP = {
    **{f: "Speech" for f in SPEECH_FEATURES},
    **{f: "Handwriting" for f in HANDWRITING_FEATURES},
    **{f: "Biomarkers" for f in BIOMARKER_FEATURES},
}

DEFAULT_QUBITS = 6
RANDOM_STATE = 42
