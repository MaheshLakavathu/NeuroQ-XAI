"""
NeuroQ-XAI: Demo Asset Generator
Synthesizes:
1. Sustained vowel phonation .wav files:
   - healthy_voice.wav (stable 150 Hz, low jitter/shimmer, high HNR)
   - parkinson_voice.wav (tremulous ~110 Hz, 5-7 Hz physiological tremor modulation, jitter, shimmer, lower HNR)
2. Handwriting Archimedean spiral images:
   - healthy_spiral.png (smooth, regular spacing, consistent line thickness)
   - parkinson_spiral.png (radial tremor perturbations, variable stroke width, micrographic shrinkage)
3. Tabular biomarker dataset:
   - sample_biomarkers.csv
"""

import numpy as np
import scipy.io.wavfile as wavfile
from PIL import Image, ImageDraw
import os
import pandas as pd


def generate_audio_samples(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    sr = 16000
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    # 1. Healthy Voice: Sustained /a/ vowel with natural slight vibrato
    f0_healthy = 155.0
    vibrato = 0.8 * np.sin(2 * np.pi * 4.5 * t)
    phase = 2 * np.pi * np.cumsum(f0_healthy + vibrato) / sr
    # Formants for /a/: ~730 Hz, 1090 Hz, 2440 Hz
    wave_healthy = (
        0.6 * np.sin(phase) +
        0.3 * np.sin(2 * phase) +
        0.2 * np.sin(3 * phase) +
        0.15 * np.sin(5 * phase) +
        0.08 * np.sin(7 * phase)
    )
    # Gentle envelope
    env = np.sin(np.pi * t / duration) ** 0.1
    wave_healthy *= env
    # Low noise
    noise_healthy = 0.005 * np.random.randn(len(t))
    wave_healthy += noise_healthy
    wave_healthy = wave_healthy / np.max(np.abs(wave_healthy)) * 0.9
    wavfile.write(os.path.join(output_dir, "healthy_voice.wav"), sr, (wave_healthy * 32767).astype(np.int16))

    # 2. Parkinsonian Voice: Dysphonic vocal tremor (5.5 Hz tremor modulation), pitch perturbations (jitter), amplitude shimmer
    f0_pd = 118.0
    # Tremor modulation in both frequency and amplitude
    tremor_mod = 12.0 * np.sin(2 * np.pi * 5.5 * t)
    jitter_noise = 6.0 * np.random.randn(len(t))
    instantaneous_f0 = f0_pd + tremor_mod + jitter_noise
    phase_pd = 2 * np.pi * np.cumsum(np.clip(instantaneous_f0, 60, 300)) / sr
    
    # Amplitude shimmer modulation (fluctuating amplitude)
    shimmer_env = 1.0 + 0.25 * np.sin(2 * np.pi * 5.5 * t + 0.5) + 0.08 * np.random.randn(len(t))
    
    wave_pd = (
        0.55 * np.sin(phase_pd) +
        0.35 * np.sin(2 * phase_pd) +
        0.25 * np.sin(3 * phase_pd) +
        0.18 * np.sin(4 * phase_pd)
    )
    wave_pd *= np.clip(shimmer_env, 0.2, 1.8) * env
    # Significant aspiration noise (lower HNR)
    noise_pd = 0.04 * np.random.randn(len(t))
    wave_pd += noise_pd
    wave_pd = wave_pd / np.max(np.abs(wave_pd)) * 0.9
    wavfile.write(os.path.join(output_dir, "parkinson_voice.wav"), sr, (wave_pd * 32767).astype(np.int16))
    print(f"[Demo Asset] Generated audio files in {output_dir}")


def generate_spiral_samples(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    width, height = 400, 400
    cx, cy = width // 2, height // 2

    # 1. Healthy Spiral: Smooth Archimedean r = a + b * theta
    img_h = Image.new("RGB", (width, height), "white")
    draw_h = ImageDraw.Draw(img_h)

    theta = np.linspace(0, 7 * np.pi, 1200)
    b = 8.0
    r_h = b * theta
    x_h = cx + r_h * np.cos(theta)
    y_h = cy + r_h * np.sin(theta)

    points_h = [(float(x_h[i]), float(y_h[i])) for i in range(len(theta))]
    draw_h.line(points_h, fill="black", width=4)
    img_h.save(os.path.join(output_dir, "healthy_spiral.png"))

    # 2. Parkinsonian Spiral: Kinetic action tremor (4-8 Hz oscillations along spiral radius), irregular stroke thickness, micrographia
    img_pd = Image.new("RGB", (width, height), "white")
    draw_pd = ImageDraw.Draw(img_pd)

    # Micrographia: spiral spacing tightens or fluctuates
    r_base = 7.2 * theta
    # High frequency tremor perturbation
    tremor = 5.5 * np.sin(28.0 * theta) + 3.0 * np.random.randn(len(theta))
    r_pd = np.maximum(2.0, r_base + tremor)
    x_pd = cx + r_pd * np.cos(theta)
    y_pd = cy + r_pd * np.sin(theta)

    # Draw with varying stroke thickness to simulate pen pressure instability
    for i in range(len(theta) - 1):
        stroke_w = int(np.clip(3 + 2.5 * np.sin(15 * theta[i]) + np.random.randint(-1, 2), 1, 6))
        draw_pd.line([(float(x_pd[i]), float(y_pd[i])), (float(x_pd[i+1]), float(y_pd[i+1]))], fill="black", width=stroke_w)

    img_pd.save(os.path.join(output_dir, "parkinson_spiral.png"))
    print(f"[Demo Asset] Generated spiral images in {output_dir}")


def generate_biomarker_csv(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    data = [
        {
            "patient_id": "PATIENT_001_HEALTHY",
            "alpha_synuclein": 1840.0,
            "dat_scan_sbr": 2.85,
            "dopamine_hva": 43.2,
            "snca_expression": 1.05,
            "lrrk2_expression": 0.95,
            "park7_dj1_expression": 1.02,
            "pink1_expression": 1.01,
            "gba_activity": 14.8,
            "nfl_serum": 11.0,
            "il6_cytokine": 1.6,
            "tnf_alpha": 4.3,
            "uric_acid": 6.0,
            "clinical_diagnosis": "Healthy_Control"
        },
        {
            "patient_id": "PATIENT_002_EARLY_PD",
            "alpha_synuclein": 1390.0,
            "dat_scan_sbr": 1.68,
            "dopamine_hva": 28.5,
            "snca_expression": 1.62,
            "lrrk2_expression": 1.48,
            "park7_dj1_expression": 0.72,
            "pink1_expression": 0.76,
            "gba_activity": 10.5,
            "nfl_serum": 20.1,
            "il6_cytokine": 3.6,
            "tnf_alpha": 7.4,
            "uric_acid": 4.2,
            "clinical_diagnosis": "Early_Stage_PD"
        },
        {
            "patient_id": "PATIENT_003_ADVANCED_PD",
            "alpha_synuclein": 890.0,
            "dat_scan_sbr": 0.82,
            "dopamine_hva": 13.8,
            "snca_expression": 2.92,
            "lrrk2_expression": 2.45,
            "park7_dj1_expression": 0.35,
            "pink1_expression": 0.39,
            "gba_activity": 5.1,
            "nfl_serum": 37.8,
            "il6_cytokine": 7.1,
            "tnf_alpha": 14.2,
            "uric_acid": 2.7,
            "clinical_diagnosis": "Advanced_PD"
        }
    ]
    df = pd.DataFrame(data)
    csv_path = os.path.join(output_dir, "sample_biomarkers.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Demo Asset] Generated biomarker CSV at {csv_path}")


if __name__ == "__main__":
    base_data_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data")
    generate_audio_samples(os.path.join(base_data_dir, "sample_audio"))
    generate_spiral_samples(os.path.join(base_data_dir, "sample_handwriting"))
    generate_biomarker_csv(base_data_dir)
