# NeuroQ-XAI: An Explainable Hybrid Quantum-Classical Multimodal Framework for Parkinson's Disease Detection Using Speech, Handwriting, and Molecular Biomarkers

**NeuroQ-XAI** is a full-stack healthcare AI engineering project integrating **Speech Acoustics**, **Handwriting Motor Kinematics**, and **Molecular/Blood Biomarkers** using **Early Multimodal Fusion**, **Qiskit Quantum Kernel Learning (`ZZFeatureMap` + `FidelityQuantumKernel`)**, **Classical vs Hybrid ML Benchmarking**, and **SHAP Explainable AI**, served via a **FastAPI** backend and **React.js + Tailwind CSS** clinical dashboard.

---

## Color Palette
All frontend interfaces and Matplotlib evaluation/SHAP charts adhere strictly to:
- **Primary (Deep Sage):** `#315C4C`
- **Accent (Soft Rose):** `#F2A7B5`
- **Background (Warm Cream):** `#FFF7E8`

---

## Project Structure

```text
NeuroQ-XAI/
├── backend/
│   ├── app.py                     # FastAPI server & REST endpoints
│   ├── config.py                  # Canonical schemas, paths & #315C4C/#F2A7B5/#FFF7E8 palette
│   ├── data/
│   │   ├── dataset_sources.py     # UCI, Kaggle, and NCBI GEO dataset catalog & loaders
│   │   └── sample_generator.py    # Synthetic .wav, spiral .png, biomarker .csv & cohort generator
│   └── ml/
│       ├── speech_analyzer.py     # Module 1: Bandpass + spectral gating, MFCC, Jitter, Shimmer, F0, HNR
│       ├── handwriting_analyzer.py# Module 2: OpenCV resize, grayscale, Otsu, stroke/pressure/GLCM/shape
│       ├── biomarker_analyzer.py  # Module 3: Deduplication, IQR winsorization, median imputation, scaling
│       ├── fusion.py              # Module 4: Early fusion, Mutual Info selection, TensorFlow encoder
│       ├── quantum_qml.py         # Module 5: Qiskit ZZFeatureMap, FidelityQuantumKernel, embeddings
│       ├── classical_models.py    # Module 6: LR, RBF-SVM, RF, XGBoost, Q-SVM, NeuroQ-Hybrid arena
│       ├── explainability.py      # Module 7: Global & local SHAP + modality contribution attribution
│       ├── evaluation.py          # Evaluation plots (ROC-AUC, Confusion Matrix, Quantum Similarity)
│       └── predictor.py           # Module 8: End-to-end training & multimodal inference engine
├── frontend/                      # React.js + Tailwind CSS + Vite healthcare dashboard
│   └── src/
│       ├── App.jsx
│       ├── api.js
│       └── pages/
│           ├── HomePage.jsx
│           ├── SpeechPage.jsx
│           ├── HandwritingPage.jsx
│           ├── BiomarkerPage.jsx
│           └── ResultsDashboard.jsx
├── docs/
│   └── ARCHITECTURE.md            # Block, UML, Use Case, Activity, Sequence, DFD, and ER diagrams
├── tests/
│   └── test_pipeline.py           # Pytest unit & FastAPI integration tests
├── run_pipeline.py                # Standalone CLI script to train, evaluate & save all plots
└── requirements.txt
```

---

## Public Dataset Sources

| Modality | Dataset | Official Repository Link |
| :--- | :--- | :--- |
| **Speech** | UCI Parkinson's Disease Dataset (Oxford) | https://archive.ics.uci.edu/dataset/174/parkinsons |
| **Handwriting** | Kaggle Parkinson's Drawings (Spiral & Wave) | https://www.kaggle.com/datasets/kmader/parkinsons-drawings |
| **Molecular Biomarkers** | NCBI GEO Whole-Blood Parkinson's Cohorts (`GSE6613` & `GSE99039`) | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE6613 |

Built-in demo `.wav`, `.png`, and `.csv` generators in `backend/data/sample_generator.py` allow immediate offline testing and demonstration.

---

## Setup & Running Locally

### 1. Backend Setup (Python 3.10+)
```bash
cd NeuroQ-XAI
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Standalone ML/QML Pipeline & Generate Plots
```bash
python run_pipeline.py
```
Plots are saved to `backend/artifacts/plots/`:
- `evaluation_comparison.png`
- `roc_curves.png`
- `confusion_matrix.png`
- `quantum_similarity_matrix.png`
- `shap_summary.png`
- `shap_feature_importance.png`
- `shap_local_waterfall.png`

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Start FastAPI Backend
```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```
API docs are available at `http://127.0.0.1:8000/docs`.

### 5. Start React + Tailwind Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.
"# NeuroQ-XAI" 
