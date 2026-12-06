"""
NeuroQ-XAI: Terminal Clinical Diagnostic Demonstrator
Runs an interactive clinical consultation demonstration across 3 patients:
1. Healthy Control (Normative)
2. Early-Stage Parkinson's Disease (Borderline/Prodromal)
3. Advanced Parkinson's Disease (Manifest)
Outputs:
- Acoustic feature metrics (MFCCs, Jitter, Shimmer, F0, HNR)
- Kinetic handwriting metrics (Tremor index, stroke width std, pressure, GLCM)
- Molecular biomarker profiles & Z-score deviation flags
- Quantum ZZFeatureMap statevector & Hilbert dimensions
- Quantum Kernel QSVC vs Classical Classifier Consensus (RF, XGBoost, SVM, LogReg)
- SHAP Explainability Waterfall & Modality Attribution %
- Neurologist Consultation Decision Narrative
"""

import os
import sys
import numpy as np
import json

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from app.modules.speech_processor import SpeechProcessor
from app.modules.handwriting_processor import HandwritingProcessor
from app.modules.biomarker_processor import BiomarkerProcessor
from app.modules.fusion_engine import MultimodalFusionEngine
from app.modules.quantum_qml import QuantumQMLEngine
from app.modules.classical_models import ClassicalMLEngine
from app.modules.xai_explainer import XAIExplainer


def print_banner():
    print("=" * 78)
    print(" NeuroQ-XAI: Explainable Hybrid Quantum-Classical Multimodal Framework")
    print(" Parkinson's Disease Detection: Speech + Handwriting + Molecular Biomarkers")
    print("=" * 78)


def run_case_demonstration(case_num: int, case_name: str, audio_file: str, img_file: str, biomarker_dict: dict):
    print(f"\n>>>>>>>>>>>>>>> RUNNING CLINICAL CASE {case_num}: {case_name.upper()} <<<<<<<<<<<<<<<")

    # 1. Speech Analysis
    speech_proc = SpeechProcessor()
    audio_path = os.path.join(os.path.dirname(__file__), "data", "sample_audio", audio_file)
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    s_res = speech_proc.process(audio_bytes)
    sf = s_res["features"]

    print("\n[Module 1: Speech Analysis Engine]")
    print(f"  • File: {audio_file} (Duration: {s_res['duration_sec']}s, Quality: {s_res['quality_status']})")
    print(f"  • Fundamental Frequency F0 : {sf['f0_mean']} Hz (Std: {sf['f0_std']} Hz)")
    print(f"  • Harmonic-to-Noise (HNR)  : {sf['hnr']} dB")
    print(f"  • Pitch Jitter (Local)     : {sf['jitter_local']*100:.3f}% (RAP: {sf['jitter_rap']*100:.3f}%)")
    print(f"  • Amplitude Shimmer (Local): {sf['shimmer_local']*100:.3f}% (APQ5: {sf['shimmer_apq5']*100:.3f}%)")
    print(f"  • MFCC-1 to MFCC-4 Coeffs  : [{sf['mfcc_1']}, {sf['mfcc_2']}, {sf['mfcc_3']}, {sf['mfcc_4']}]")

    # 2. Handwriting Analysis
    hw_proc = HandwritingProcessor()
    img_path = os.path.join(os.path.dirname(__file__), "data", "sample_handwriting", img_file)
    with open(img_path, "rb") as f:
        img_bytes = f.read()
    h_res = hw_proc.process(img_bytes)
    hf = h_res["features"]

    print("\n[Module 2: Handwriting Analysis Engine]")
    print(f"  • File: {img_file} (Target Canvas: {h_res['dimensions']})")
    print(f"  • Spiral Tremor Index      : {hf['tremor_index']} (Spectral Entropy: {hf['spectral_entropy']})")
    print(f"  • Stroke Width Variability : Mean={hf['stroke_width_mean']} mm, Std={hf['stroke_width_std']} mm")
    print(f"  • Writing Pressure Proxy   : Mean={hf['pressure_mean']}, Gradient={hf['pressure_gradient']}")
    print(f"  • GLCM Texture Contrast    : {hf['glcm_contrast']} (Homogeneity: {hf['glcm_homogeneity']})")

    # 3. Biomarker Processing
    bio_proc = BiomarkerProcessor()
    b_res = bio_proc.process(biomarker_dict)
    print("\n[Module 3: Molecular Biomarker Engine]")
    print(f"  • Alpha-Synuclein (CSF)    : {biomarker_dict['alpha_synuclein']} pg/mL")
    print(f"  • DaTscan Striatal SBR     : {biomarker_dict['dat_scan_sbr']} (Normal range: 2.5 - 3.5)")
    print(f"  • Homovanillic Acid (HVA)  : {biomarker_dict['dopamine_hva']} ng/mL")
    print(f"  • SNCA Gene Expression     : {biomarker_dict['snca_expression']} relative mRNA")
    print(f"  • Neurofilament Light (NfL): {biomarker_dict['nfl_serum']} pg/mL")
    print("  • Pathological Clinical Flags:")
    flags = [flag for flag in b_res["clinical_flags"] if flag["pathological_indicator"]]
    if flags:
        for fl in flags:
            print(f"     [!] {fl['biomarker'].upper()}: {fl['value']} {fl['unit']} ({fl['status']}, Z={fl['z_score']})")
    else:
        print("     [OK] All molecular markers remain within normative reference baselines.")

    # 4. Multimodal Fusion
    fusion = MultimodalFusionEngine(quantum_qubits=6)
    fused_vec = fusion.concatenate_modalities(s_res["vector"], h_res["vector"], b_res["vector"])
    X_scaled, X_quantum = fusion.transform(fused_vec)
    print(f"\n[Module 4: Multimodal Early Fusion]")
    print(f"  • Fused Vector Dimensionality : {len(fused_vec)} features (Speech: 24, Vision: 14, Biomarkers: 12)")
    print(f"  • Top Salient Qubit Features  : {', '.join(fusion.get_selected_quantum_feature_names())}")

    # 5. Quantum QML
    qml = QuantumQMLEngine(num_qubits=6, reps=2)
    q_embed = qml.generate_quantum_embedding(X_quantum[0])
    print(f"\n[Module 5: Quantum Machine Learning (Qiskit ZZFeatureMap)]")
    print(f"  • Qubit Register Size        : {q_embed['num_qubits']} Qubits (Statevector Dimension = {q_embed['hilbert_space_dim']})")
    print(f"  • Quantum Entanglement Entropy: {q_embed['entanglement_entropy']}")
    print(f"  • Pauli <Z_i> Expectation     : {q_embed['pauli_z_expectations']}")

    # 6. Prediction Engine
    clf = ClassicalMLEngine(quantum_engine=qml)
    clf._fit_default_baseline()
    pred_res = clf.predict_single(X_scaled, X_quantum)

    print(f"\n[Module 6: Multi-Model Inference & Consensus]")
    for model_name, info in pred_res["model_breakdown"].items():
        print(f"  • {model_name:24}: {info['prediction']} (Prob={info['probability']*100:.1f}%, Conf={info['confidence_pct']}%)")
    print(f"  -------------------------------------------------------------")
    print(f"  FINAL CONSENSUS VERDICT      : {pred_res['prediction'].upper()}")
    print(f"  CONFIDENCE SCORE             : {pred_res['confidence_score']}%")
    print(f"  RISK PERCENTAGE              : {pred_res['risk_percentage']}% ({pred_res['risk_category']})")
    print(f"  CLINICAL VERDICT             : {pred_res['clinical_verdict']}")

    # 7. Explainable AI (SHAP)
    xai = XAIExplainer(feature_names=fusion.feature_names, modality_slices=fusion.modality_slices)
    shap_res = xai.explain_instance(X_scaled[0])
    mod = shap_res["modality_contributions"]

    print(f"\n[Module 7: Explainable AI (SHAP Attribution)]")
    print(f"  • Modality Decomposition     : Speech = {mod['speech_percentage']}%, Handwriting = {mod['handwriting_percentage']}%, Biomarkers = {mod['biomarker_percentage']}%")
    print(f"  • Dominant Modality Driver   : {mod['dominant_modality']}")
    print("  • Top Decisive Risk Factors  :")
    for f in shap_res["top_features"][:4]:
        direction = "+" if f["shap_value"] > 0 else "-"
        print(f"     [{direction}] {f['display_name']:34} (SHAP={f['shap_value']:+.4f} | {f['impact']})")
    print(f"\n  [Neurologist Decision Summary]:")
    print(f"  \"{shap_res['clinical_narrative']}\"")
    print("=" * 78)


def main():
    print_banner()

    # Case 1: Healthy Control
    run_case_demonstration(
        1, "Healthy Control Subject",
        "healthy_voice.wav", "healthy_spiral.png",
        {
            "alpha_synuclein": 1820.0, "dat_scan_sbr": 2.90, "dopamine_hva": 44.5,
            "snca_expression": 1.02, "lrrk2_expression": 0.98, "park7_dj1_expression": 1.05,
            "pink1_expression": 1.02, "gba_activity": 15.2, "nfl_serum": 10.5,
            "il6_cytokine": 1.7, "tnf_alpha": 4.2, "uric_acid": 6.1
        }
    )

    # Case 2: Advanced Parkinson's Disease
    run_case_demonstration(
        2, "Manifest Parkinson's Disease Patient",
        "parkinson_voice.wav", "parkinson_spiral.png",
        {
            "alpha_synuclein": 890.0, "dat_scan_sbr": 0.82, "dopamine_hva": 13.8,
            "snca_expression": 2.92, "lrrk2_expression": 2.45, "park7_dj1_expression": 0.35,
            "pink1_expression": 0.39, "gba_activity": 5.1, "nfl_serum": 37.8,
            "il6_cytokine": 7.1, "tnf_alpha": 14.2, "uric_acid": 2.7
        }
    )


if __name__ == "__main__":
    main()
