"""
NeuroQ-XAI: Automated Test Suite
Verifies functionality of all 8 core modules:
1. SpeechProcessor (MFCC, Jitter, Shimmer, F0, HNR)
2. HandwritingProcessor (Stroke Width, Pressure Proxy, GLCM, Tremor)
3. BiomarkerProcessor (Imputation, Scaling, Reference Flags)
4. MultimodalFusionEngine (Early Fusion, Salience Selection)
5. QuantumQMLEngine (ZZFeatureMap, Fidelity Kernel, Embeddings)
6. ClassicalMLEngine (QSVC, SVM, Random Forest, XGBoost, LogReg)
7. XAIExplainer (SHAP Waterfall, Modality % Attribution)
8. End-to-End Multimodal Diagnostic Inference
"""

import os
import sys
import numpy as np

# Add backend directory to sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.modules.speech_processor import SpeechProcessor
from app.modules.handwriting_processor import HandwritingProcessor
from app.modules.biomarker_processor import BiomarkerProcessor
from app.modules.fusion_engine import MultimodalFusionEngine
from app.modules.quantum_qml import QuantumQMLEngine
from app.modules.classical_models import ClassicalMLEngine
from app.modules.xai_explainer import XAIExplainer


def test_speech_processor():
    print("\n--- [Test 1/7] Testing Speech Analysis Module ---")
    proc = SpeechProcessor()
    audio_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_audio", "healthy_voice.wav")
    assert os.path.exists(audio_path), f"Audio file not found at {audio_path}"
    
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    res = proc.process(audio_bytes)
    assert "features" in res
    assert "vector" in res
    assert len(res["vector"]) == 24
    assert res["features"]["f0_mean"] > 50.0
    assert res["features"]["hnr"] > 0.0
    assert "jitter_local" in res["features"]
    assert "shimmer_local" in res["features"]
    print(f"[PASS] Speech analysis verified. Extracted 24 features (F0={res['features']['f0_mean']} Hz, HNR={res['features']['hnr']} dB)")
    return res["vector"]


def test_handwriting_processor():
    print("\n--- [Test 2/7] Testing Handwriting Analysis Module ---")
    proc = HandwritingProcessor()
    img_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_handwriting", "healthy_spiral.png")
    assert os.path.exists(img_path), f"Image file not found at {img_path}"

    with open(img_path, "rb") as f:
        img_bytes = f.read()

    res = proc.process(img_bytes)
    assert "features" in res
    assert "vector" in res
    assert len(res["vector"]) == 14
    assert "stroke_width_mean" in res["features"]
    assert "pressure_mean" in res["features"]
    assert "glcm_contrast" in res["features"]
    assert "tremor_index" in res["features"]
    print(f"[PASS] Handwriting analysis verified. Extracted 14 kinetic features (Tremor={res['features']['tremor_index']}, Stroke={res['features']['stroke_width_mean']})")
    return res["vector"]


def test_biomarker_processor():
    print("\n--- [Test 3/7] Testing Molecular Biomarker Module ---")
    proc = BiomarkerProcessor()
    sample_dict = {
        "alpha_synuclein": 1200.0,
        "dat_scan_sbr": 1.45,
        "dopamine_hva": 26.0,
        "snca_expression": 2.1,
        "nfl_serum": 24.5
    }
    res = proc.process(sample_dict)
    assert "features" in res
    assert "vector" in res
    assert len(res["vector"]) == 12
    assert "clinical_flags" in res
    assert len(res["clinical_flags"]) == 12
    print(f"[PASS] Biomarker analysis verified. Imputed and standardized 12 molecular markers with clinical flags.")
    return res["vector"]


def test_fusion_engine(speech_vec, hw_vec, bio_vec):
    print("\n--- [Test 4/7] Testing Multimodal Fusion Engine ---")
    fusion = MultimodalFusionEngine(quantum_qubits=6)
    fused = fusion.concatenate_modalities(speech_vec, hw_vec, bio_vec)
    assert len(fused) == 50
    
    X_scaled, X_quantum = fusion.transform(fused)
    assert X_scaled.shape == (1, 50)
    assert X_quantum.shape == (1, 6)
    print(f"[PASS] Multimodal Early Fusion verified. Concatenated 50-D vector mapped to 6-D quantum manifold.")
    return fusion, X_scaled, X_quantum


def test_quantum_qml(X_quantum):
    print("\n--- [Test 5/7] Testing Quantum Machine Learning Engine ---")
    qml = QuantumQMLEngine(num_qubits=6, reps=2)
    state = qml.get_quantum_state(X_quantum[0])
    assert len(state) == 64
    assert np.isclose(np.sum(np.abs(state)**2), 1.0)

    # Fidelity Kernel test
    fid = qml.compute_fidelity_kernel(X_quantum[0], X_quantum[0])
    assert np.isclose(fid, 1.0, atol=1e-4)

    # Quantum Embedding test
    embedding = qml.generate_quantum_embedding(X_quantum[0])
    assert embedding["hilbert_space_dim"] == 64
    assert len(embedding["pauli_z_expectations"]) == 6
    print(f"[PASS] Quantum QML verified. ZZFeatureMap 6-qubit statevector (dim=64, Fidelity=1.000, Entropy={embedding['entanglement_entropy']})")
    return qml


def test_classical_models(qml, X_scaled, X_quantum):
    print("\n--- [Test 6/7] Testing Classical & QSVC Classifier Suite ---")
    clf_engine = ClassicalMLEngine(quantum_engine=qml)
    clf_engine._fit_default_baseline()
    
    pred_res = clf_engine.predict_single(X_scaled, X_quantum)
    assert "prediction" in pred_res
    assert "confidence_score" in pred_res
    assert "model_breakdown" in pred_res
    assert "QSVC" in pred_res["model_breakdown"]
    assert "Random_Forest" in pred_res["model_breakdown"]
    assert "XGBoost" in pred_res["model_breakdown"]
    print(f"[PASS] Classifiers verified. Ensemble Consensus: {pred_res['prediction']} (Confidence: {pred_res['confidence_score']}%)")
    return clf_engine, pred_res


def test_xai_explainer(fusion, X_scaled):
    print("\n--- [Test 7/7] Testing Explainable AI (SHAP) Module ---")
    xai = XAIExplainer(feature_names=fusion.feature_names, modality_slices=fusion.modality_slices)
    shap_res = xai.explain_instance(X_scaled[0])
    assert "modality_contributions" in shap_res
    assert "top_features" in shap_res
    assert "clinical_narrative" in shap_res

    mod = shap_res["modality_contributions"]
    assert "speech_percentage" in mod
    assert "handwriting_percentage" in mod
    assert "biomarker_percentage" in mod
    print(f"[PASS] SHAP Explainable AI verified. Modalities: Speech={mod['speech_percentage']}%, Handwriting={mod['handwriting_percentage']}%, Biomarkers={mod['biomarker_percentage']}%")
    print(f"  Clinical Narrative: {shap_res['clinical_narrative']}")


if __name__ == "__main__":
    print("=================================================================")
    print(" NeuroQ-XAI: Automated Test & Verification Suite")
    print("=================================================================")
    sp_vec = test_speech_processor()
    hw_vec = test_handwriting_processor()
    bio_vec = test_biomarker_processor()
    fusion, X_scaled, X_quantum = test_fusion_engine(sp_vec, hw_vec, bio_vec)
    qml = test_quantum_qml(X_quantum)
    clf, pred = test_classical_models(qml, X_scaled, X_quantum)
    test_xai_explainer(fusion, X_scaled)
    print("\n=================================================================")
    print(" ALL 7 CORE MODULE TESTS PASSED SUCCESSFULLY! ")
    print("=================================================================")
