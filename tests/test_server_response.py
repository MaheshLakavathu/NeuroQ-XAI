"""
NeuroQ-XAI: FastAPI Test Client Verification
Tests the API routes and confirms that the dashboard HTML serves the modern light theme.
"""

import os
import sys

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from starlette.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_dashboard_light_theme():
    print("[TEST] Testing Dashboard Light Theme Serving at '/' ...")
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    # Verify exact light theme color codes and fonts are present
    assert "#4F46E5" in html, "Primary Soft Indigo #4F46E5 not found in dashboard HTML"
    assert "#06B6D4" in html, "Secondary Sky Blue #06B6D4 not found in dashboard HTML"
    assert "#14B8A6" in html, "Accent Teal #14B8A6 not found in dashboard HTML"
    assert "#F8FAFC" in html, "Background #F8FAFC not found in dashboard HTML"
    assert "Plus Jakarta Sans" in html or "Inter" in html, "Typography font not found in dashboard HTML"
    print("[PASS] Dashboard successfully serves modern clean light theme with requested color palette!")


def test_api_endpoints():
    print("[TEST] Testing API Health endpoint '/api/health' ...")
    h_res = client.get("/api/health")
    assert h_res.status_code == 200
    data = h_res.json()
    assert data["status"] == "ONLINE"
    assert "quantum_engine" in data
    print(f"[PASS] Health API Online: Qubits={data['quantum_engine']['qubits']}, FeatureMap={data['quantum_engine']['feature_map']}")

    print("[TEST] Testing Benchmark endpoint '/api/models/benchmark' ...")
    b_res = client.get("/api/models/benchmark")
    assert b_res.status_code == 200
    b_data = b_res.json()
    assert "benchmarks" in b_data
    assert "QSVC" in b_data["benchmarks"]
    print(f"[PASS] Benchmark API Online: Best Model={b_data['best_model']}, QSVC Acc={b_data['benchmarks']['QSVC']['accuracy']}%")

    print("[TEST] Testing Demo Cases endpoint '/api/demo-cases' ...")
    c_res = client.get("/api/demo-cases")
    assert c_res.status_code == 200
    c_data = c_res.json()
    assert len(c_data["cases"]) == 3
    print(f"[PASS] Demo Cases API Online: Loaded {len(c_data['cases'])} preconfigured clinical patient profiles.")


if __name__ == "__main__":
    test_dashboard_light_theme()
    test_api_endpoints()
    print("\n[ALL TESTS PASSED] Modern Light Theme Dashboard & APIs fully verified!")
