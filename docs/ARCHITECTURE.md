# NeuroQ-XAI System Architecture & Design Diagrams

This document presents the complete system design for **NeuroQ-XAI: An Explainable Hybrid Quantum-Classical Multimodal Framework for Parkinson's Disease Detection Using Speech, Handwriting, and Molecular Biomarkers**.

---

## 1. System Block Diagram

```mermaid
flowchart LR
    subgraph Inputs["Multimodal Patient Inputs"]
        S["Voice Recording (.wav)"]
        H["Handwriting Spiral / Wave (.png/.jpg)"]
        B["Molecular Biomarker Panel (.csv)"]
    end

    subgraph Preprocessing["Modality Feature Extraction"]
        SA["SpeechAnalyzer (Denoising, MFCC, Jitter, Shimmer, F0, HNR)"]
        HA["HandwritingAnalyzer (Resize, Grayscale, Otsu, Stroke, Pressure, GLCM, Shape)"]
        BA["BiomarkerAnalyzer (Clean, IQR Clip, Median Impute, StandardScaler)"]
    end

    subgraph Fusion["Multimodal Fusion & Selection"]
        EF["Early Fusion (38-D Vector)"]
        MI["Mutual Information Feature Selector + TensorFlow Bottleneck"]
    end

    subgraph QML["Quantum Machine Learning (Qiskit)"]
        ZZ["ZZFeatureMap (6 Qubits, Linear Entanglement)"]
        FK["FidelityQuantumKernel & Quantum Embeddings"]
    end

    subgraph Modeling["Classification & XAI"]
        ARENA["Model Arena (LR, RBF-SVM, RF, XGBoost, Q-SVM, NeuroQ-Hybrid)"]
        SHAP["SHAP Explainer (Local & Global + Modality Attribution)"]
        OUT["Prediction: PD vs Healthy + Confidence + Risk %"]
    end

    S --> SA --> EF
    H --> HA --> EF
    B --> BA --> EF
    EF --> MI --> ZZ --> FK --> ARENA --> SHAP --> OUT
    MI --> ARENA
```

---

## 2. UML Class Diagram

```mermaid
classDiagram
    class SpeechAnalyzer {
        +int target_sr
        +StandardScaler scaler
        +load_audio(wav_path)
        +remove_noise(y, sr)
        +analyze(wav_path) dict
    }

    class HandwritingAnalyzer {
        +tuple target_size
        +StandardScaler scaler
        +preprocess(image_path) dict
        +extract_features(prep) dict
        +analyze(image_path) dict
    }

    class BiomarkerAnalyzer {
        +SimpleImputer imputer
        +StandardScaler scaler
        +clean_and_preprocess(df_raw, fit) dict
        +analyze_csv(csv_path, row_index) dict
    }

    class MultimodalFusionEngine {
        +int n_selected_features
        +SelectKBest selector
        +MinMaxScaler quantum_scaler
        +fuse_dictionaries(speech, hw, bio) ndarray
        +fit_transform(X_df, y) dict
        +transform(X) dict
    }

    class QuantumFeatureKernelEngine {
        +int n_qubits
        +ZZFeatureMap feature_map
        +FidelityQuantumKernel quantum_kernel
        +KernelPCA kernel_pca
        +compute_kernel_matrix(X1, X2) ndarray
        +fit(X_train_quantum) dict
        +transform_kernel_and_embeddings(X) dict
    }

    class HybridModelArena {
        +dict models
        +dict benchmarks
        +string best_model_name
        +train_and_benchmark(...) dict
    }

    class NeuroQExplainer {
        +model
        +list feature_names
        +compute_shap_values(X) ndarray
        +compute_global_explanations(X_eval) dict
        +explain_local_prediction(x_single, label, risk) dict
    }

    class NeuroQPredictor {
        +MultimodalFusionEngine fusion_engine
        +QuantumFeatureKernelEngine quantum_engine
        +HybridModelArena arena
        +NeuroQExplainer explainer
        +train_pipeline(cohort_df) dict
        +predict_multimodal(speech, hw, bio) dict
    }

    NeuroQPredictor *-- MultimodalFusionEngine
    NeuroQPredictor *-- QuantumFeatureKernelEngine
    NeuroQPredictor *-- HybridModelArena
    NeuroQPredictor *-- NeuroQExplainer
    NeuroQPredictor ..> SpeechAnalyzer : consumes features
    NeuroQPredictor ..> HandwritingAnalyzer : consumes features
    NeuroQPredictor ..> BiomarkerAnalyzer : consumes features
```

---

## 3. Use Case Diagram

```mermaid
flowchart LR
    Clinician(["Clinician / Neurologist"])
    Researcher(["ML / QML Researcher"])
    Patient(["Patient Screening Session"])

    subgraph NeuroQSystem["NeuroQ-XAI Web Platform"]
        UC1(["UC1: Upload & Denoise Voice (.wav)"])
        UC2(["UC2: Upload & Segment Handwriting Image"])
        UC3(["UC3: Upload & Clean Biomarker CSV"])
        UC4(["UC4: Run Hybrid Quantum-Classical Prediction"])
        UC5(["UC5: Inspect SHAP Local & Global Explanations"])
        UC6(["UC6: Compare Classifiers & ROC-AUC / Confusion Matrix"])
        UC7(["UC7: Inspect Qiskit ZZFeatureMap & Similarity Matrix"])
        UC8(["UC8: Access Public Datasets (UCI, Kaggle, GEO)"])
    end

    Patient --> UC1
    Patient --> UC2
    Clinician --> UC1
    Clinician --> UC2
    Clinician --> UC3
    Clinician --> UC4
    Clinician --> UC5
    Researcher --> UC6
    Researcher --> UC7
    Researcher --> UC8
```

---

## 4. Activity Diagram

```mermaid
flowchart TD
    Start(["Start Multimodal Screening"]) --> Upload["Upload Speech .wav, Handwriting .png, Biomarker .csv"]
    Upload --> ParallelPrep{"Extract Modality Features"}
    ParallelPrep -->|"Speech"| SProc["Bandpass + Spectral Gating -> MFCC, Jitter, Shimmer, F0, HNR"]
    ParallelPrep -->|"Handwriting"| HProc["Resize 256x256, Grayscale, Otsu -> Stroke, Pressure, GLCM, Shape"]
    ParallelPrep -->|"Biomarkers"| BProc["Deduplicate, IQR Clip, Median Impute, Scale -> 12 Molecular Markers"]

    SProc --> Fuse["Early Fusion (38 Features) + Mutual Info Feature Selection"]
    HProc --> Fuse
    BProc --> Fuse

    Fuse --> QMap["Map Top 6 Features to [0, pi] -> Qiskit ZZFeatureMap"]
    QMap --> QKern["Evaluate FidelityQuantumKernel & Quantum Embeddings"]
    QKern --> Classify["Run Best Trained Classifier (Hybrid / Q-SVM / XGBoost / RF)"]
    Classify --> Check{"Risk >= 50%?"}
    Check -->|"Yes"| PD["Predict: Parkinson's Disease"]
    Check -->|"No"| HC["Predict: Healthy Control"]
    PD --> XAI["Compute Local SHAP Values & Dominant Modality"]
    HC --> XAI
    XAI --> Display["Render Risk %, Confidence, Plots in React Dashboard"]
    Display --> End(["End"])
```

---

## 5. Sequence Diagram

```mermaid
sequenceDiagram
    actor User as Clinician / User
    participant UI as React + Tailwind Dashboard
    participant API as FastAPI Backend
    participant Mod as Modality Analyzers
    participant QML as Qiskit Quantum Engine
    participant Pred as Hybrid Model & SHAP

    User->>UI: Upload .wav, .png, .csv (or select Demo)
    UI->>API: POST /api/speech/analyze
    API->>Mod: SpeechAnalyzer.analyze()
    Mod-->>API: Speech features + waveform
    API-->>UI: 200 OK (Speech telemetry)

    UI->>API: POST /api/handwriting/analyze
    API->>Mod: HandwritingAnalyzer.analyze()
    Mod-->>API: Handwriting features + base64 previews
    API-->>UI: 200 OK (Image stages)

    UI->>API: POST /api/biomarkers/analyze
    API->>Mod: BiomarkerAnalyzer.analyze_csv()
    Mod-->>API: Cleaned stats + patient biomarkers
    API-->>UI: 200 OK (Biomarker summary)

    User->>UI: Click Predict Diagnosis
    UI->>API: POST /api/predict
    API->>QML: Fuse features -> ZZFeatureMap -> FidelityQuantumKernel
    QML-->>API: Quantum embeddings + cohort fidelity
    API->>Pred: Predict class + compute local SHAP values
    Pred-->>API: Prediction, Confidence, Risk %, Dominant Modality, SHAP Plot
    API-->>UI: 200 OK (Full diagnostic report)
    UI-->>User: Render Results & XAI Dashboard
```

---

## 6. Data Flow Diagram (DFD — Level 1)

```mermaid
flowchart LR
    E1["Patient / Clinician"]
    E2["Public Repositories (UCI, Kaggle, GEO)"]

    P1(("1.0 Speech Feature Extraction"))
    P2(("2.0 Handwriting Image Processing"))
    P3(("3.0 Biomarker Cleaning & Scaling"))
    P4(("4.0 Multimodal Fusion & MI Selection"))
    P5(("5.0 Qiskit Quantum Kernel Mapping"))
    P6(("6.0 Hybrid Classification & SHAP XAI"))

    D1[("D1: Cohort Multimodal Dataset")]
    D2[("D2: Trained Models & Artifacts")]
    D3[("D3: Evaluation & SHAP Plots")]

    E1 -->|"Raw .wav"| P1
    E1 -->|"Handwriting Image"| P2
    E1 -->|"Biomarker CSV"| P3
    E2 -->|"Benchmark Datasets"| D1

    P1 -->|"14 Speech Features"| P4
    P2 -->|"12 Handwriting Features"| P4
    P3 -->|"12 Biomarker Features"| P4
    D1 -->|"Training Matrix"| P4

    P4 -->|"6 Selected Quantum Angles"| P5
    P4 -->|"Selected Classical Vector"| P6
    P5 -->|"Kernel Matrix & Embeddings"| P6
    D2 <-->|"Model Weights & Scalers"| P6
    P6 -->|"Styled Plots (#315C4C, #F2A7B5, #FFF7E8)"| D3
    P6 -->|"Diagnosis, Risk %, SHAP Narrative"| E1
```

---

## 7. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    PATIENT ||--o{ SCREENING_SESSION : undergoes
    SCREENING_SESSION ||--|| SPEECH_RECORDING : includes
    SCREENING_SESSION ||--|| HANDWRITING_SAMPLE : includes
    SCREENING_SESSION ||--|| BIOMARKER_PANEL : includes
    SCREENING_SESSION ||--|| FUSED_FEATURE_VECTOR : generates
    FUSED_FEATURE_VECTOR ||--|| QUANTUM_EMBEDDING : maps_to
    QUANTUM_EMBEDDING ||--|| PREDICTION_RESULT : produces
    PREDICTION_RESULT ||--|{ SHAP_EXPLANATION : explained_by
    MODEL_BENCHMARK ||--o{ PREDICTION_RESULT : serves

    PATIENT {
        string patient_id PK
        int age
        string sex
        string cohort_source
    }
    SCREENING_SESSION {
        string session_id PK
        string patient_id FK
        datetime created_at
        string active_modalities
    }
    SPEECH_RECORDING {
        string speech_id PK
        string session_id FK
        float f0_mean
        float jitter_local
        float shimmer_local
        float hnr_db
    }
    HANDWRITING_SAMPLE {
        string hw_id PK
        string session_id FK
        float stroke_width_mean
        float writing_pressure_mean
        float shape_tortuosity
        float gradient_entropy
    }
    BIOMARKER_PANEL {
        string bio_id PK
        string session_id FK
        float alpha_synuclein_pg_ml
        float dopamine_ng_ml
        float snca_gene_expr
        float nfl_pg_ml
    }
    FUSED_FEATURE_VECTOR {
        string vector_id PK
        string session_id FK
        int total_dims
        string selected_features_json
    }
    QUANTUM_EMBEDDING {
        string q_id PK
        string vector_id FK
        int n_qubits
        float mean_fidelity
        string pauli_z_json
    }
    PREDICTION_RESULT {
        string pred_id PK
        string q_id FK
        string model_name
        string predicted_label
        float confidence_score
        float risk_percentage
    }
    SHAP_EXPLANATION {
        string shap_id PK
        string pred_id FK
        string feature_name
        string modality
        float shap_value
    }
    MODEL_BENCHMARK {
        string model_name PK
        float accuracy
        float precision
        float recall
        float f1_score
        float roc_auc
    }
```
