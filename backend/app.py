"""FastAPI Backend Server for NeuroQ-XAI.

Exposes:
- GET  /api/health
- GET  /api/datasets
- POST /api/speech/analyze
- POST /api/handwriting/analyze
- POST /api/biomarkers/analyze
- POST /api/predict
- GET  /api/metrics
- POST /api/train
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Dict, Any
import tempfile
import shutil

# Allow running `python backend/app.py` directly from project root or backend/
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import DATA_DIR, PALETTE
from backend.data.dataset_sources import get_dataset_catalog
from backend.data.sample_generator import ensure_demo_assets
from backend.ml.speech_analyzer import SpeechAnalyzer
from backend.ml.handwriting_analyzer import HandwritingAnalyzer
from backend.ml.biomarker_analyzer import BiomarkerAnalyzer
from backend.ml.predictor import NeuroQPredictor


speech_analyzer = SpeechAnalyzer()
handwriting_analyzer = HandwritingAnalyzer()
biomarker_analyzer = BiomarkerAnalyzer()
predictor = NeuroQPredictor()
demo_assets: Dict[str, Path] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global demo_assets
    demo_assets = ensure_demo_assets()
    if not predictor.is_ready:
        predictor.train_pipeline()
    yield


app = FastAPI(
    title="NeuroQ-XAI API",
    description=(
        "Explainable Hybrid Quantum-Classical Multimodal Framework for "
        "Parkinson's Disease Detection (Speech, Handwriting, Molecular Biomarkers)"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    speech_features: Optional[Dict[str, float]] = None
    handwriting_features: Optional[Dict[str, float]] = None
    biomarker_features: Optional[Dict[str, float]] = None
    demo_profile: Optional[str] = None  # "parkinson" or "healthy"


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "project": "NeuroQ-XAI",
        "model_ready": predictor.is_ready,
        "best_model": predictor.arena.best_model_name if predictor.is_ready else None,
        "quantum_backend": predictor.quantum_engine.backend_mode,
        "palette": PALETTE,
    }


@app.get("/api/datasets")
def list_datasets() -> Dict[str, Any]:
    return {
        "datasets": get_dataset_catalog(),
        "demo_samples": {
            "speech": ["parkinson", "healthy"],
            "handwriting": ["parkinson", "healthy"],
            "biomarkers": "demo_biomarkers.csv (120 cohort rows)",
        },
    }


@app.post("/api/speech/analyze")
async def analyze_speech(
    file: Optional[UploadFile] = File(default=None),
    demo_type: Optional[str] = Query(default=None, description="Use 'parkinson' or 'healthy' demo WAV"),
) -> Dict[str, Any]:
    if file is None and demo_type is None:
        raise HTTPException(status_code=400, detail="Provide a .wav file or demo_type=parkinson|healthy.")

    if demo_type is not None:
        assets = demo_assets or ensure_demo_assets()
        key = "speech_pd" if demo_type.lower().startswith("p") else "speech_hc"
        result = speech_analyzer.analyze(assets[key])
        result["source"] = f"demo:{key}"
        return result

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        result = speech_analyzer.analyze(tmp_path)
        result["source"] = file.filename
        return result
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Speech processing failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/handwriting/analyze")
async def analyze_handwriting(
    file: Optional[UploadFile] = File(default=None),
    demo_type: Optional[str] = Query(default=None, description="Use 'parkinson' or 'healthy' demo spiral"),
) -> Dict[str, Any]:
    if file is None and demo_type is None:
        raise HTTPException(status_code=400, detail="Provide an image file or demo_type=parkinson|healthy.")

    if demo_type is not None:
        assets = demo_assets or ensure_demo_assets()
        key = "hw_pd" if demo_type.lower().startswith("p") else "hw_hc"
        result = handwriting_analyzer.analyze(assets[key])
        result["source"] = f"demo:{key}"
        return result

    suffix = Path(file.filename or "spiral.png").suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        result = handwriting_analyzer.analyze(tmp_path)
        result["source"] = file.filename
        return result
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Handwriting analysis failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/biomarkers/analyze")
async def analyze_biomarkers(
    file: Optional[UploadFile] = File(default=None),
    demo: bool = Query(default=False, description="Load built-in demo biomarker CSV"),
    row_index: int = Query(default=0, ge=0, description="Patient row index to extract for prediction"),
) -> Dict[str, Any]:
    if file is None and not demo:
        raise HTTPException(status_code=400, detail="Provide a biomarker CSV file or demo=true.")

    if demo:
        assets = demo_assets or ensure_demo_assets()
        result = biomarker_analyzer.analyze_csv(assets["biomarkers_csv"], row_index=row_index)
        result["source"] = "demo_biomarkers.csv"
        return result

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        result = biomarker_analyzer.analyze_csv(tmp_path, row_index=row_index)
        result["source"] = file.filename
        return result
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Biomarker CSV parsing failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/predict")
def predict_parkinson(payload: PredictionRequest) -> Dict[str, Any]:
    if not predictor.is_ready:
        predictor.train_pipeline()

    speech_f = payload.speech_features
    hw_f = payload.handwriting_features
    bio_f = payload.biomarker_features

    if payload.demo_profile is not None:
        assets = demo_assets or ensure_demo_assets()
        is_pd = payload.demo_profile.lower().startswith("p")
        speech_f = speech_analyzer.analyze(assets["speech_pd" if is_pd else "speech_hc"])["features"]
        hw_f = handwriting_analyzer.analyze(assets["hw_pd" if is_pd else "hw_hc"])["features"]

        import pandas as pd
        bio_df = pd.read_csv(assets["biomarkers_csv"])
        target_rows = bio_df[bio_df["label"] == (1 if is_pd else 0)]
        target_idx = int(target_rows.index[0]) if len(target_rows) > 0 else 0
        bio_f = biomarker_analyzer.analyze_csv(assets["biomarkers_csv"], row_index=target_idx)["features"]

    if speech_f is None and hw_f is None and bio_f is None:
        raise HTTPException(
            status_code=400,
            detail="Supply at least one modality feature dict or set demo_profile='parkinson'|'healthy'.",
        )

    result = predictor.predict_multimodal(
        speech_features=speech_f,
        handwriting_features=hw_f,
        biomarker_features=bio_f,
    )
    result["extracted_inputs"] = {
        "speech_features": speech_f,
        "handwriting_features": hw_f,
        "biomarker_features": bio_f,
    }
    return result


@app.get("/api/metrics")
def get_evaluation_metrics() -> Dict[str, Any]:
    if not predictor.is_ready:
        predictor.train_pipeline()
    return predictor.training_report


@app.post("/api/train")
def retrain_pipeline() -> Dict[str, Any]:
    report = predictor.train_pipeline()
    return {
        "status": "retrained",
        "best_model": report["benchmarks"]["best_model_name"],
        "best_metrics": report["benchmarks"]["best_metrics"],
        "quantum_backend": report["quantum"]["backend_mode"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=True)
