"""Synthetic Multimodal Dataset & Sample Generator for NeuroQ-XAI.

Generates:
1. Realistic sustained vowel .wav recordings (healthy vs Parkinson's tremor/jitter/shimmer).
2. Realistic Archimedes spiral handwriting .png images (smooth vs tremor micrographia).
3. Realistic molecular biomarker .csv tables (Alpha-Synuclein, Dopamine, Gene Expression, Blood).
4. An aligned multimodal cohort CSV for end-to-end training & evaluation.
"""

from pathlib import Path
from typing import Dict, Tuple
import wave
import numpy as np
import pandas as pd
import cv2

from backend.config import (
    DATA_DIR,
    SPEECH_FEATURES,
    HANDWRITING_FEATURES,
    BIOMARKER_FEATURES,
    RANDOM_STATE,
)


def generate_voice_wav(
    output_path: Path,
    parkinson: bool = False,
    duration_sec: float = 2.5,
    sample_rate: int = 22050,
    seed: int = 42,
) -> Path:
    """Synthesize a sustained vowel /a/ audio recording with controlled acoustic markers."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)

    base_f0 = rng.uniform(118.0, 145.0) if parkinson else rng.uniform(140.0, 185.0)
    jitter_depth = rng.uniform(0.025, 0.055) if parkinson else rng.uniform(0.003, 0.010)
    shimmer_depth = rng.uniform(0.18, 0.34) if parkinson else rng.uniform(0.03, 0.08)
    noise_level = rng.uniform(0.055, 0.095) if parkinson else rng.uniform(0.012, 0.025)

    # Frequency modulation (jitter / vocal tremor ~5 Hz + micro-perturbation)
    f_mod = base_f0 * (
        1.0
        + jitter_depth * np.sin(2 * np.pi * 5.2 * t)
        + (jitter_depth * 0.6) * rng.normal(0, 1, size=t.shape)
    )
    phase = 2 * np.pi * np.cumsum(f_mod) / sample_rate

    # Harmonic glottal pulse train (formant-like harmonic decay)
    signal = (
        0.60 * np.sin(phase)
        + 0.25 * np.sin(2 * phase)
        + 0.12 * np.sin(3 * phase)
        + 0.05 * np.sin(4 * phase)
    )

    # Amplitude modulation (shimmer)
    amp_env = 1.0 + shimmer_depth * np.sin(2 * np.pi * 4.5 * t) + (shimmer_depth * 0.4) * rng.normal(0, 1, size=t.shape)
    signal = signal * np.clip(amp_env, 0.35, 1.65)

    # Breathiness / aspiration noise
    signal = signal + noise_level * rng.normal(0, 1, size=t.shape)

    # Smooth fade-in/out and normalize to 16-bit PCM
    fade_len = int(0.05 * sample_rate)
    signal[:fade_len] *= np.linspace(0, 1, fade_len)
    signal[-fade_len:] *= np.linspace(1, 0, fade_len)
    signal = signal / (np.max(np.abs(signal)) + 1e-8) * 0.85
    pcm = (signal * 32767).astype(np.int16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return output_path


def generate_handwriting_spiral(
    output_path: Path,
    parkinson: bool = False,
    size: int = 320,
    seed: int = 42,
) -> Path:
    """Synthesize an Archimedes spiral handwriting image with healthy vs PD motor traits."""
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size), 248, dtype=np.uint8)
    # Subtle paper texture
    paper_noise = rng.normal(0, 2.5, size=(size, size))
    canvas = np.clip(canvas + paper_noise, 225, 255).astype(np.uint8)

    cx, cy = size // 2, size // 2
    turns = 3.5
    num_pts = 900
    theta = np.linspace(0.2, turns * 2 * np.pi, num_pts)

    # Micrographia (smaller radius) and resting tremor (~4-6 cycles/turn) for PD
    scale = rng.uniform(5.2, 6.2) if parkinson else rng.uniform(7.2, 8.0)
    tremor_amp = rng.uniform(3.2, 6.0) if parkinson else rng.uniform(0.3, 0.9)
    tremor_freq = rng.uniform(7.0, 11.0)

    r = scale * theta + tremor_amp * np.sin(tremor_freq * theta) + rng.normal(0, 0.7 if parkinson else 0.15, num_pts)
    x = np.clip((cx + r * np.cos(theta)).astype(int), 4, size - 5)
    y = np.clip((cy + r * np.sin(theta)).astype(int), 4, size - 5)

    for i in range(1, num_pts):
        # PD patients often show variable/lighter pressure and uneven stroke thickness
        if parkinson:
            thickness = int(rng.choice([2, 3, 4], p=[0.45, 0.35, 0.20]))
            ink_intensity = int(rng.integers(65, 130))
        else:
            thickness = int(rng.choice([3, 4], p=[0.4, 0.6]))
            ink_intensity = int(rng.integers(20, 50))
        cv2.line(canvas, (x[i - 1], y[i - 1]), (x[i], y[i]), color=ink_intensity, thickness=thickness, lineType=cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def generate_biomarker_csv(
    output_path: Path,
    n_samples: int = 120,
    include_missing: bool = True,
    seed: int = RANDOM_STATE,
) -> Path:
    """Generate a molecular biomarker CSV dataset with realistic PD vs Healthy distributions."""
    rng = np.random.default_rng(seed)
    labels = np.array([1 if i < n_samples // 2 else 0 for i in range(n_samples)])
    rng.shuffle(labels)

    rows = []
    for idx, y in enumerate(labels):
        is_pd = y == 1
        row = {
            "patient_id": f"NQ-{1000 + idx}",
            "bio_alpha_synuclein_pg_ml": rng.normal(1480, 210) if is_pd else rng.normal(890, 145),
            "bio_dopamine_ng_ml": rng.normal(14.2, 3.8) if is_pd else rng.normal(31.5, 5.2),
            "bio_homovanillic_acid": rng.normal(7.1, 1.9) if is_pd else rng.normal(14.8, 2.4),
            "bio_dat_binding_ratio": rng.normal(1.38, 0.26) if is_pd else rng.normal(2.65, 0.32),
            "bio_snca_gene_expr": rng.normal(8.6, 0.95) if is_pd else rng.normal(6.4, 0.72),
            "bio_lrrk2_gene_expr": rng.normal(7.9, 0.85) if is_pd else rng.normal(6.1, 0.65),
            "bio_park7_gene_expr": rng.normal(5.1, 0.75) if is_pd else rng.normal(7.3, 0.80),
            "bio_pink1_gene_expr": rng.normal(4.8, 0.70) if is_pd else rng.normal(7.0, 0.75),
            "bio_crp_mg_l": rng.normal(5.4, 1.8) if is_pd else rng.normal(1.9, 0.7),
            "bio_uric_acid_mg_dl": rng.normal(3.9, 0.8) if is_pd else rng.normal(5.6, 0.9),
            "bio_nfl_pg_ml": rng.normal(34.5, 8.2) if is_pd else rng.normal(13.8, 3.6),
            "bio_il6_pg_ml": rng.normal(6.8, 2.1) if is_pd else rng.normal(2.2, 0.8),
            "label": int(y),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if include_missing:
        feature_cols = BIOMARKER_FEATURES
        mask = rng.random((n_samples, len(feature_cols))) < 0.04
        for r_i in range(n_samples):
            for c_i, col in enumerate(feature_cols):
                if mask[r_i, c_i]:
                    df.loc[r_i, col] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def generate_multimodal_cohort(
    n_samples: int = 240,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Create an aligned multimodal cohort dataframe across Speech, Handwriting, and Biomarkers."""
    rng = np.random.default_rng(seed)
    labels = np.array([1] * (n_samples // 2) + [0] * (n_samples - n_samples // 2))
    rng.shuffle(labels)

    # Latent disease severity factor (adds realistic cross-modal correlation + overlap)
    severity = np.where(labels == 1, rng.normal(1.0, 0.42, n_samples), rng.normal(0.0, 0.42, n_samples))

    data: Dict[str, np.ndarray] = {"label": labels}

    # 1. Speech features
    data["speech_f0_mean"] = 165.0 - 24.0 * severity + rng.normal(0, 12.0, n_samples)
    data["speech_f0_min"] = data["speech_f0_mean"] - rng.uniform(18, 36, n_samples)
    data["speech_f0_max"] = data["speech_f0_mean"] + rng.uniform(22, 48, n_samples)
    data["speech_jitter_local"] = np.clip(0.004 + 0.014 * severity + rng.normal(0, 0.004, n_samples), 0.001, 0.08)
    data["speech_jitter_rap"] = np.clip(data["speech_jitter_local"] * 0.55 + rng.normal(0, 0.002, n_samples), 0.0005, 0.05)
    data["speech_shimmer_local"] = np.clip(0.025 + 0.065 * severity + rng.normal(0, 0.015, n_samples), 0.01, 0.25)
    data["speech_shimmer_apq3"] = np.clip(data["speech_shimmer_local"] * 0.52 + rng.normal(0, 0.008, n_samples), 0.005, 0.15)
    data["speech_hnr_db"] = np.clip(23.5 - 6.8 * severity + rng.normal(0, 2.2, n_samples), 6.0, 32.0)
    data["speech_mfcc_1_mean"] = -220.0 + 38.0 * severity + rng.normal(0, 20.0, n_samples)
    data["speech_mfcc_2_mean"] = 105.0 - 19.0 * severity + rng.normal(0, 14.0, n_samples)
    data["speech_mfcc_3_mean"] = -18.0 + 11.0 * severity + rng.normal(0, 8.0, n_samples)
    data["speech_mfcc_4_mean"] = 24.0 - 9.0 * severity + rng.normal(0, 7.0, n_samples)
    data["speech_mfcc_1_std"] = np.clip(22.0 + 11.0 * severity + rng.normal(0, 4.5, n_samples), 5.0, 65.0)
    data["speech_mfcc_2_std"] = np.clip(16.0 + 8.5 * severity + rng.normal(0, 3.8, n_samples), 4.0, 50.0)

    # 2. Handwriting features
    data["hw_stroke_width_mean"] = np.clip(3.6 - 0.9 * severity + rng.normal(0, 0.45, n_samples), 1.0, 7.0)
    data["hw_stroke_width_std"] = np.clip(0.45 + 0.55 * severity + rng.normal(0, 0.18, n_samples), 0.1, 2.5)
    data["hw_writing_pressure_mean"] = np.clip(0.82 - 0.24 * severity + rng.normal(0, 0.08, n_samples), 0.2, 1.0)
    data["hw_writing_pressure_std"] = np.clip(0.06 + 0.10 * severity + rng.normal(0, 0.03, n_samples), 0.01, 0.4)
    data["hw_texture_contrast"] = np.clip(18.0 + 14.0 * severity + rng.normal(0, 4.0, n_samples), 4.0, 60.0)
    data["hw_texture_homogeneity"] = np.clip(0.92 - 0.12 * severity + rng.normal(0, 0.04, n_samples), 0.4, 0.99)
    data["hw_texture_energy"] = np.clip(0.76 - 0.15 * severity + rng.normal(0, 0.05, n_samples), 0.2, 0.98)
    data["hw_gradient_entropy"] = np.clip(2.1 + 1.15 * severity + rng.normal(0, 0.35, n_samples), 0.5, 5.5)
    data["hw_shape_tortuosity"] = np.clip(1.08 + 0.42 * severity + rng.normal(0, 0.14, n_samples), 1.0, 2.8)
    data["hw_hu_moment_1"] = np.clip(0.22 + 0.11 * severity + rng.normal(0, 0.04, n_samples), 0.05, 0.8)
    data["hw_hu_moment_2"] = np.clip(0.04 + 0.05 * severity + rng.normal(0, 0.02, n_samples), 0.001, 0.3)
    data["hw_contour_density"] = np.clip(0.14 - 0.04 * severity + rng.normal(0, 0.02, n_samples), 0.02, 0.35)

    # 3. Molecular Biomarker features
    data["bio_alpha_synuclein_pg_ml"] = np.clip(880.0 + 590.0 * severity + rng.normal(0, 160.0, n_samples), 300.0, 2500.0)
    data["bio_dopamine_ng_ml"] = np.clip(31.5 - 16.5 * severity + rng.normal(0, 4.2, n_samples), 3.0, 50.0)
    data["bio_homovanillic_acid"] = np.clip(14.6 - 7.2 * severity + rng.normal(0, 2.0, n_samples), 1.5, 25.0)
    data["bio_dat_binding_ratio"] = np.clip(2.62 - 1.18 * severity + rng.normal(0, 0.25, n_samples), 0.5, 4.0)
    data["bio_snca_gene_expr"] = np.clip(6.4 + 2.1 * severity + rng.normal(0, 0.75, n_samples), 3.0, 12.0)
    data["bio_lrrk2_gene_expr"] = np.clip(6.1 + 1.7 * severity + rng.normal(0, 0.65, n_samples), 3.0, 11.5)
    data["bio_park7_gene_expr"] = np.clip(7.3 - 2.0 * severity + rng.normal(0, 0.70, n_samples), 2.5, 11.0)
    data["bio_pink1_gene_expr"] = np.clip(7.0 - 2.1 * severity + rng.normal(0, 0.68, n_samples), 2.0, 11.0)
    data["bio_crp_mg_l"] = np.clip(1.9 + 3.4 * severity + rng.normal(0, 1.1, n_samples), 0.2, 14.0)
    data["bio_uric_acid_mg_dl"] = np.clip(5.6 - 1.6 * severity + rng.normal(0, 0.75, n_samples), 1.5, 9.5)
    data["bio_nfl_pg_ml"] = np.clip(13.5 + 20.5 * severity + rng.normal(0, 5.0, n_samples), 4.0, 65.0)
    data["bio_il6_pg_ml"] = np.clip(2.2 + 4.4 * severity + rng.normal(0, 1.2, n_samples), 0.4, 16.0)

    ordered_cols = SPEECH_FEATURES + HANDWRITING_FEATURES + BIOMARKER_FEATURES + ["label"]
    df = pd.DataFrame(data)[ordered_cols]
    return df


def ensure_demo_assets() -> Dict[str, Path]:
    """Generate and return paths to ready-to-use demo files for all modalities."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    assets = {
        "speech_pd": generate_voice_wav(DATA_DIR / "demo_speech_parkinson.wav", parkinson=True, seed=101),
        "speech_hc": generate_voice_wav(DATA_DIR / "demo_speech_healthy.wav", parkinson=False, seed=202),
        "hw_pd": generate_handwriting_spiral(DATA_DIR / "demo_spiral_parkinson.png", parkinson=True, seed=101),
        "hw_hc": generate_handwriting_spiral(DATA_DIR / "demo_spiral_healthy.png", parkinson=False, seed=202),
        "biomarkers_csv": generate_biomarker_csv(DATA_DIR / "demo_biomarkers.csv", n_samples=120, seed=RANDOM_STATE),
    }
    cohort_path = DATA_DIR / "multimodal_cohort.csv"
    if not cohort_path.exists():
        df = generate_multimodal_cohort(n_samples=240, seed=RANDOM_STATE)
        df.to_csv(cohort_path, index=False)
    assets["cohort_csv"] = cohort_path
    return assets
