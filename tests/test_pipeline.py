"""End-to-end automated test suite for NeuroQ-XAI."""

import numpy as np
from fastapi.testclient import TestClient

from backend.config import (
    SPEECH_FEATURES,
    HANDWRITING_FEATURES,
    BIOMARKER_FEATURES,
    DEFAULT_QUBITS,
)
from backend.data.sample_generator import ensure_demo_assets, generate_multimodal_cohort
from backend.ml.speech_analyzer import SpeechAnalyzer
from backend.ml.handwriting_analyzer import HandwritingAnalyzer
from backend.ml.biomarker_analyzer import BiomarkerAnalyzer
from backend.ml.fusion import MultimodalFusionEngine
from backend.ml.quantum_qml import QuantumFeatureKernelEngine
from backend.ml.predictor import NeuroQPredictor
from backend.app import app


def test_speech_analyzer_extracts_all_features():
    assets = ensure_demo_assets()
    analyzer = SpeechAnalyzer()
    res = analyzer.analyze(assets["speech_pd"])
    assert res["modality"] == "Speech"
    assert set(SPEECH_FEATURES).issubset(res["features"].keys())
    assert len(res["waveform_preview"]) == 80


def test_handwriting_analyzer_preprocessing_and_features():
    assets = ensure_demo_assets()
    analyzer = HandwritingAnalyzer()
    res = analyzer.analyze(assets["hw_pd"])
    assert res["modality"] == "Handwriting"
    assert set(HANDWRITING_FEATURES).issubset(res["features"].keys())
    assert res["previews"]["grayscale"].startswith("data:image/png;base64,")
    assert res["previews"]["stroke_width_map"].startswith("data:image/png;base64,")


def test_biomarker_analyzer_cleans_and_imputes():
    assets = ensure_demo_assets()
    analyzer = BiomarkerAnalyzer()
    res = analyzer.analyze_csv(assets["biomarkers_csv"], row_index=0)
    assert res["modality"] == "Biomarkers"
    assert set(BIOMARKER_FEATURES).issubset(res["features"].keys())
    assert res["cleaning_summary"]["rows_analyzed"] > 0


def test_quantum_kernel_matrix_properties():
    rng = np.random.default_rng(42)
    X = rng.uniform(0, np.pi, size=(8, DEFAULT_QUBITS))
    q_engine = QuantumFeatureKernelEngine(n_qubits=DEFAULT_QUBITS, reps=2)
    K = q_engine.compute_kernel_matrix(X)
    assert K.shape == (8, 8)
    assert np.allclose(np.diag(K), 1.0, atol=1e-4)
    assert np.allclose(K, K.T, atol=1e-4)


def test_multimodal_fusion_and_predictor():
    cohort = generate_multimodal_cohort(n_samples=120, seed=42)
    predictor = NeuroQPredictor()
    report = predictor.train_pipeline(cohort_df=cohort)
    assert report["benchmarks"]["best_metrics"]["accuracy"] >= 0.70
    assert "shap_summary" in report["plots"]
    assert "confusion_matrix" in report["plots"]

    assets = ensure_demo_assets()
    sp = SpeechAnalyzer().analyze(assets["speech_pd"])["features"]
    hw = HandwritingAnalyzer().analyze(assets["hw_pd"])["features"]
    bio = BiomarkerAnalyzer().analyze_csv(assets["biomarkers_csv"], row_index=0)["features"]
    out = predictor.predict_multimodal(sp, hw, bio)
    assert out["prediction"] in {"Parkinson's Disease", "Healthy Control"}
    assert 0.0 <= out["risk_percentage"] <= 100.0
    assert out["explainability"]["dominant_modality"] in {"Speech", "Handwriting", "Biomarkers"}


def test_fastapi_endpoints():
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        ds = client.get("/api/datasets")
        assert ds.status_code == 200
        assert len(ds.json()["datasets"]) == 3

        sp = client.post("/api/speech/analyze?demo_type=parkinson")
        assert sp.status_code == 200

        hw = client.post("/api/handwriting/analyze?demo_type=healthy")
        assert hw.status_code == 200

        bio = client.post("/api/biomarkers/analyze?demo=true")
        assert bio.status_code == 200

        pred = client.post("/api/predict", json={"demo_profile": "parkinson"})
        assert pred.status_code == 200
        assert "risk_percentage" in pred.json()
