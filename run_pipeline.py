"""Standalone CLI runner for training, evaluating, and plotting NeuroQ-XAI."""

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.config import PLOTS_DIR, ARTIFACTS_DIR
from backend.data.sample_generator import ensure_demo_assets
from backend.ml.speech_analyzer import SpeechAnalyzer
from backend.ml.handwriting_analyzer import HandwritingAnalyzer
from backend.ml.biomarker_analyzer import BiomarkerAnalyzer
from backend.ml.predictor import NeuroQPredictor


def main() -> None:
    print("=== NeuroQ-XAI: Hybrid Quantum-Classical Multimodal Pipeline ===")
    assets = ensure_demo_assets()
    print(f"Demo multimodal assets ready in: {assets['cohort_csv'].parent}")

    predictor = NeuroQPredictor()
    report = predictor.train_pipeline()

    print("\n--- Model Benchmarks ---")
    for row in report["benchmarks"]["ranking"]:
        print(
            f"  {row['model']:<42} | Acc={row['accuracy']:.3f} | "
            f"Prec={row['precision']:.3f} | Rec={row['recall']:.3f} | "
            f"F1={row['f1_score']:.3f} | AUC={row['roc_auc']:.3f}"
        )

    print(f"\nBest Selected Model : {report['benchmarks']['best_model_name']}")
    print(f"Quantum Backend     : {report['quantum']['backend_mode']}")
    print(f"Dominant Modality   : {report['global_xai']['dominant_global_modality']}")
    print(f"Saved Plots Dir     : {PLOTS_DIR}")

    # Run sample inference on synthesized PD patient
    speech_res = SpeechAnalyzer().analyze(assets["speech_pd"])
    hw_res = HandwritingAnalyzer().analyze(assets["hw_pd"])
    bio_res = BiomarkerAnalyzer().analyze_csv(assets["biomarkers_csv"], row_index=0)

    pred = predictor.predict_multimodal(
        speech_features=speech_res["features"],
        handwriting_features=hw_res["features"],
        biomarker_features=bio_res["features"],
    )
    print("\n--- Sample Patient Prediction ---")
    print(f"  Prediction       : {pred['prediction']}")
    print(f"  Confidence Score : {pred['confidence_score']}%")
    print(f"  Risk Percentage  : {pred['risk_percentage']}% ({pred['risk_level']})")
    print(f"  Explanation      : {pred['explainability']['narrative']}")

    summary_path = ARTIFACTS_DIR / "pipeline_summary.json"
    serializable = {
        "best_model": report["benchmarks"]["best_model_name"],
        "best_metrics": report["benchmarks"]["best_metrics"],
        "quantum": {k: v for k, v in report["quantum"].items() if k != "circuit_diagram"},
        "sample_prediction": {
            "prediction": pred["prediction"],
            "confidence_score": pred["confidence_score"],
            "risk_percentage": pred["risk_percentage"],
            "dominant_modality": pred["explainability"]["dominant_modality"],
        },
    }
    summary_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
