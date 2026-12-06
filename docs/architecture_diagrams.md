# NeuroQ-XAI: Complete System Architecture & Engineering Blueprints

This document provides the formal software engineering architecture and mathematical specifications for **NeuroQ-XAI: An Explainable Hybrid Quantum-Classical Multimodal Framework for Parkinson's Disease Detection Using Speech, Handwriting, and Molecular Biomarkers**.

---

## 1. System Block Diagram

```mermaid
graph TB
    subgraph Inputs["1. Multimodal Diagnostic Acquisition Layer"]
        IN1["Voice Audio (.wav)"]
        IN2["Spiral/Wave Image (PNG/JPG)"]
        IN3["Molecular Biomarkers (CSV/EHR)"]
    end

    subgraph Processing["2. Signal & Vision Processing Layer"]
        P1["Module 1: Speech Processor<br/>• Noise Removal (Butterworth & Pre-emphasis)<br/>• F0 & HNR Autocorrelation<br/>• Jitter (local, rap, ppq5)<br/>• Shimmer (local, apq3, apq5)<br/>• 13-Coefficient MFCC Filterbanks"]
        P2["Module 2: Handwriting Processor<br/>• Otsu Adaptive Binarization & Skeletonization<br/>• Euclidean Distance Transform (Stroke Width)<br/>• Pixel Intensity Depth (Pressure Proxy)<br/>• GLCM Matrix (Contrast, Homogeneity, Energy)<br/>• Tremor Spectral Entropy & Boundary Tortuosity"]
        P3["Module 3: Biomarker Processor<br/>• Median/KNN Imputation<br/>• Outlier Clipping to Biological Limits<br/>• Alpha-Synuclein, DaTscan SBR, HVA<br/>• Gene Expressions (SNCA, LRRK2, DJ-1, PINK1, GBA)<br/>• Blood Cytokines (NfL, IL-6, TNF-alpha, Urate)"]
    end

    subgraph Fusion["3. Multimodal Fusion & Feature Selection Layer"]
        F1["Early Fusion Engine: Unified Concatenation Vector X in R^50"]
        F2["Mutual Information / SelectKBest Salient Selection -> Salient X_q in R^6"]
        F3["Modality Origin Boundary Tracking (Speech: 0-24, Vision: 24-38, Bio: 38-50)"]
    end

    subgraph Quantum["4. Quantum Machine Learning (Qiskit) Layer"]
        Q1["6-Qubit Parameterized ZZFeatureMap Circuit<br/>U_Phi(x) = exp(i * sum phi_j Z_j + sum phi_jk Z_j Z_k) H^(\otimes n)"]
        Q2["Fidelity Quantum State Evolution |psi(x)> in C^64"]
        Q3["Fidelity Quantum Gram Matrix Computation<br/>K_ij = |<psi(x_i) | psi(x_j)>|^2"]
        Q4["Pauli Z Expectation Vectors & Entanglement Entropy"]
    end

    subgraph Classical["5. Classical Ensemble & Benchmark Layer"]
        C1["QSVC (Quantum Kernel Support Vector Classifier)"]
        C2["Classical RBF Support Vector Machine"]
        C3["Random Forest Ensemble (100 Trees)"]
        C4["XGBoost / Gradient Boosting Classifier"]
        C5["ElasticNet Logistic Regression"]
        C6["Stratified 5-Fold Cross-Validation & Metric Engine"]
    end

    subgraph XAI["6. Explainable AI (SHAP) Layer"]
        X1["TreeExplainer & KernelExplainer Engine"]
        X2["Local SHAP Waterfall Displacements (phi_i)"]
        X3["Multimodal Attribution Breakdown (% Speech, % Handwriting, % Biomarkers)"]
        X4["Automated Clinical Decision Narrative Generator"]
    end

    subgraph Presentation["7. Presentation & API Layer"]
        UI1["FastAPI High-Performance REST Service"]
        UI2["Modern React + Tailwind CSS Clinical Dashboard"]
        UI3["Interactive ROC Curves, Confusion Matrices & Quantum Heatmaps"]
    end

    IN1 --> P1
    IN2 --> P2
    IN3 --> P3
    P1 --> F1
    P2 --> F1
    P3 --> F1
    F1 --> F2
    F1 --> F3
    F2 --> Q1 --> Q2 --> Q3 --> C1
    F1 --> C2 & C3 & C4 & C5
    C1 & C2 & C3 & C4 & C5 --> C6
    C3 & C4 --> X1
    X1 --> X2 & X3 & X4
    C6 & X2 & X3 & X4 --> UI1 --> UI2 & UI3
```

---

## 2. UML Class Diagram

```mermaid
classDiagram
    class SpeechProcessor {
        +int target_sr
        +load_audio(bytes) Tuple~ndarray, int~
        +remove_noise(ndarray, int) ndarray
        +extract_f0_and_hnr(ndarray, int) Tuple
        +extract_jitter(ndarray) Dict
        +extract_shimmer(ndarray, int, ndarray) Dict
        +extract_mfcc(ndarray, int, int) ndarray
        +process(bytes) Dict
    }

    class HandwritingProcessor {
        +Tuple target_size
        +load_image(bytes) ndarray
        +preprocess_image(ndarray) Dict
        +extract_stroke_width(ndarray, ndarray) Dict
        +extract_pressure_proxy(ndarray, ndarray) Dict
        +extract_glcm_texture(ndarray) Dict
        +extract_tremor_and_shape(ndarray, ndarray) Dict
        +process(bytes) Dict
    }

    class BiomarkerProcessor {
        +Dict REFERENCE_RANGES
        +List FEATURE_KEYS
        +ndarray means
        +ndarray stds
        +parse_input(Any) Dict
        +clean_and_impute(Dict) Dict
        +scale_features(Dict) ndarray
        +generate_clinical_flags(Dict) List
        +process(Any) Dict
    }

    class MultimodalFusionEngine {
        +int quantum_qubits
        +StandardScaler scaler
        +SelectKBest selector
        +Dict modality_slices
        +List feature_names
        +concatenate_modalities(List, List, List) ndarray
        +fit(ndarray, ndarray) void
        +transform(ndarray) Tuple~ndarray, ndarray~
        +decompose_modality_contributions(ndarray) Dict
    }

    class QuantumQMLEngine {
        +int num_qubits
        +int reps
        +bool use_qiskit_native
        +encode_quantum_state_qiskit(ndarray) ndarray
        +encode_quantum_state_analytical(ndarray) ndarray
        +get_quantum_state(ndarray) ndarray
        +compute_fidelity_kernel(ndarray, ndarray) float
        +compute_quantum_kernel_matrix(ndarray, ndarray) ndarray
        +generate_quantum_embedding(ndarray) Dict
    }

    class ClassicalMLEngine {
        +QuantumQMLEngine quantum_engine
        +Dict models
        +Dict benchmark_results
        +str best_model_name
        +init_models() void
        +train_and_benchmark(ndarray, ndarray, ndarray, ndarray, ndarray, ndarray) Dict
        +predict_single(ndarray, ndarray) Dict
    }

    class XAIExplainer {
        +List feature_names
        +Dict modality_slices
        +Explainer explainer
        +float base_value
        +fit_explainer(model, ndarray) void
        +explain_instance(ndarray, Dict) Dict
        -_decompose_modalities(ndarray) Dict
        -_generate_clinical_narrative(List, Dict) str
    }

    class FastAPIApplication {
        +SpeechProcessor speech_proc
        +HandwritingProcessor handwriting_proc
        +BiomarkerProcessor biomarker_proc
        +MultimodalFusionEngine fusion_engine
        +QuantumQMLEngine quantum_engine
        +ClassicalMLEngine classical_engine
        +XAIExplainer xai_explainer
        +analyze_speech(UploadFile) Dict
        +analyze_handwriting(UploadFile) Dict
        +analyze_biomarker(UploadFile, str) Dict
        +predict_multimodal(UploadFile, UploadFile, UploadFile, str) Dict
        +get_model_benchmarks() Dict
        +get_demo_cases() Dict
    }

    FastAPIApplication --> SpeechProcessor
    FastAPIApplication --> HandwritingProcessor
    FastAPIApplication --> BiomarkerProcessor
    FastAPIApplication --> MultimodalFusionEngine
    FastAPIApplication --> QuantumQMLEngine
    FastAPIApplication --> ClassicalMLEngine
    FastAPIApplication --> XAIExplainer
    ClassicalMLEngine --> QuantumQMLEngine
```

---

## 3. Use Case Diagram

```mermaid
graph LR
    subgraph Actors
        N["Neurologist / Clinician"]
        P["Patient / Subject"]
        A["Research Administrator"]
    end

    subgraph System["NeuroQ-XAI Platform"]
        UC1["Record/Upload Sustained Voice Phonations"]
        UC2["Upload Spiral/Wave Handwriting Drawings"]
        UC3["Input Clinical Biomarkers (CSV / Form)"]
        UC4["Trigger Multimodal Quantum-Classical Diagnosis"]
        UC5["Inspect Hybrid Model Consensus (QSVC, RF, XGB, SVM)"]
        UC6["Review SHAP Waterfall & Risk Drivers"]
        UC7["Examine Modality Contribution Breakdown"]
        UC8["View Quantum State Embeddings & Fidelity Kernel Heatmap"]
        UC9["Benchmark Classical vs Quantum Classifiers"]
        UC10["Export Diagnostic PDF Clinical Report"]
    end

    P --> UC1
    P --> UC2
    N --> UC1
    N --> UC2
    N --> UC3
    N --> UC4
    N --> UC5
    N --> UC6
    N --> UC7
    N --> UC8
    N --> UC10
    A --> UC9
    A --> UC8
```

---

## 4. Activity Diagram

```mermaid
stateDiagram-v2
    [*] --> PatientDataIntake
    state PatientDataIntake {
        [*] --> SelectInputMode
        SelectInputMode --> LoadDemoCase: Click 1-Click Clinical Case
        SelectInputMode --> UploadCustomFiles: Upload WAV, Image & CSV
        LoadDemoCase --> PreprocessingStage
        UploadCustomFiles --> PreprocessingStage
    }

    state PreprocessingStage {
        [*] --> ForkModality
        state ForkModality <<fork>>
        ForkModality --> SpeechProcess: Audio Bytes
        ForkModality --> VisionProcess: Image Bytes
        ForkModality --> BioProcess: CSV/JSON

        SpeechProcess: Extract F0, HNR, Jitter, Shimmer, MFCCs
        VisionProcess: Otsu Binarization, Stroke Width, GLCM, Tremor Index
        BioProcess: Impute Missing, Clip Outliers, Flag Abnormal Ranges

        SpeechProcess --> JoinModality
        VisionProcess --> JoinModality
        BioProcess --> JoinModality
        state JoinModality <<join>>
    }

    state EarlyFusionAndFeatureSelection {
        JoinModality --> ConcatenateVector: Form 50-D Early Fusion Vector
        ConcatenateVector --> StandardScale: Normalize against Healthy Population
        StandardScale --> SelectTopFeatures: Mutual Information selects k=6 Salient Qubits
    }

    state QuantumClassicalInference {
        SelectTopFeatures --> QuantumStatePrep: Apply ZZFeatureMap U_Phi(x)
        QuantumStatePrep --> ComputeQuantumKernel: Evaluate Fidelity Kernel Matrix K_ij
        ComputeQuantumKernel --> RunQSVC: Evaluate Quantum SVC Hyperplane
        StandardScale --> RunClassicalEnsemble: RF, XGBoost, RBF-SVM, LogReg
        RunQSVC --> AggregateConsensus: Merge Posterior Probabilities
        RunClassicalEnsemble --> AggregateConsensus
    }

    state ExplainableAI {
        AggregateConsensus --> ComputeSHAP: TreeExplainer computes Shapley Values
        ComputeSHAP --> GenerateWaterfall: Rank Top Positive & Negative Risk Factors
        ComputeSHAP --> CalculateModalityRatio: Decompose % Speech vs % Vision vs % Bio
        CalculateModalityRatio --> FormulateClinicalNarrative: Synthesize Neurological Consultation Text
    }

    state OutputDashboard {
        FormulateClinicalNarrative --> DisplayResults: Render Verdict, Risk Score, SHAP & Charts
        DisplayResults --> [*]
    }
```

---

## 5. Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Neurologist / User
    participant UI as React Frontend
    participant API as FastAPI Router
    participant Speech as SpeechProcessor
    participant Vision as HandwritingProcessor
    participant Bio as BiomarkerProcessor
    participant Fusion as FusionEngine
    participant Quantum as QuantumQMLEngine
    participant Classical as ClassicalMLEngine
    participant XAI as XAIExplainer

    Clinician->>UI: Selects Patient (or uploads Voice, Spiral, CSV)
    Clinician->>UI: Clicks "Run Multimodal Quantum Diagnosis"
    UI->>API: POST /api/predict/multimodal (Multipart Form)
    
    par Parallel Modality Processing
        API->>Speech: process(audio_bytes)
        Speech-->>API: 24 Acoustic Features (MFCC, Jitter, Shimmer, F0, HNR)
    and
        API->>Vision: process(image_bytes)
        Vision-->>API: 14 Kinetic Features (Stroke Width, GLCM, Tremor Index)
    and
        API->>Bio: process(biomarker_bytes)
        Bio-->>API: 12 Biomarkers & Clinical Flags
    end

    API->>Fusion: concatenate_modalities(speech_vec, hw_vec, bio_vec)
    Fusion-->>API: Fused 50-D Vector
    API->>Fusion: transform(fused_vector)
    Fusion-->>API: X_scaled (50-D), X_quantum (6-D)

    par Quantum & Classical Execution
        API->>Quantum: generate_quantum_embedding(X_quantum)
        Quantum-->>API: Pauli Z Expectations, Hilbert Dim (2^6=64)
        API->>Quantum: compute_quantum_kernel_matrix(X_quantum, X_train_q)
        Quantum-->>API: Gram Matrix K
        API->>Classical: predict_single(X_scaled, X_quantum)
        Classical-->>API: QSVC + RF + XGB + SVM Predictions & Consensus Probability
    end

    API->>XAI: explain_instance(X_scaled[0])
    XAI-->>API: SHAP Waterfall, Modality % Attribution, Clinical Narrative

    API-->>UI: Complete Diagnostic JSON Payload
    UI-->>Clinician: Visualizes Verdict Badge, SHAP Waterfall, Modality Pie Chart & Quantum Heatmap
```

---

## 6. Data Flow Diagram (DFD)

### DFD Level 0: Context Diagram

```mermaid
graph TD
    User["Clinician / Neurologist"]
    Sys["NeuroQ-XAI Diagnostic Framework"]
    DB[("Multimodal EHR & Reference Norms Database")]

    User -->|"Submits Audio, Handwriting Image, Biomarkers"| Sys
    Sys -->|"Retrieves Historical Cohort Data & Baselines"| DB
    DB -->|"Returns Baseline Statistics & Kernel Vectors"| Sys
    Sys -->|"Delivers Diagnostic Verdict, Confidence Score, SHAP Attribution & Audit Report"| User
```

### DFD Level 1: System Decomposition

```mermaid
graph LR
    subgraph DataInputs["Patient Input Streams"]
        D1["Voice .wav"]
        D2["Spiral .png"]
        D3["Biomarkers .csv"]
    end

    subgraph Process1["1.0 Modality Extraction"]
        P1_1["1.1 Acoustic Analyzer"]
        P1_2["1.2 Morphological Vision Analyzer"]
        P1_3["1.3 Molecular Clinical Screener"]
    end

    subgraph Process2["2.0 Fusion & Representation"]
        P2_1["2.1 Early Feature Concatenator"]
        P2_2["2.2 Mutual Information Selector"]
    end

    subgraph Process3["3.0 Quantum Space Mapping"]
        P3_1["3.1 ZZFeatureMap Circuit Encoder"]
        P3_2["3.2 Fidelity Kernel Evaluator"]
    end

    subgraph Process4["4.0 Model Inference & Benchmarking"]
        P4_1["4.1 QSVC Classifier"]
        P4_2["4.2 Classical Ensemble Classifiers"]
        P4_3["4.3 Consensus Decision Logic"]
    end

    subgraph Process5["5.0 Explainable AI (SHAP)"]
        P5_1["5.1 Shapley Value Attribution"]
        P5_2["5.2 Modality Contribution Decomposer"]
        P5_3["5.3 Clinical Narrative Synthesizer"]
    end

    subgraph Output["Clinical Dashboard"]
        Out1["Risk Stratification & SHAP Visualizer"]
    end

    D1 --> P1_1
    D2 --> P1_2
    D3 --> P1_3
    P1_1 & P1_2 & P1_3 --> P2_1
    P2_1 --> P2_2
    P2_2 --> P3_1 --> P3_2 --> P4_1
    P2_1 --> P4_2
    P4_1 & P4_2 --> P4_3
    P4_3 --> P5_1
    P5_1 --> P5_2 --> P5_3
    P4_3 & P5_3 --> Out1
```

---

## 7. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    PATIENT ||--o{ DIAGNOSTIC_SESSION : undergoes
    DIAGNOSTIC_SESSION ||--|| SPEECH_RECORD : contains
    DIAGNOSTIC_SESSION ||--|| HANDWRITING_RECORD : contains
    DIAGNOSTIC_SESSION ||--|| BIOMARKER_RECORD : contains
    DIAGNOSTIC_SESSION ||--|| FUSION_PROFILE : produces
    DIAGNOSTIC_SESSION ||--|| PREDICTION_RESULT : generates
    PREDICTION_RESULT ||--|| QUANTUM_EVALUATION : includes
    PREDICTION_RESULT ||--|| SHAP_EXPLANATION : explained_by
    DIAGNOSTIC_SESSION ||--o{ CLINICAL_AUDIT_LOG : tracks

    PATIENT {
        string patient_id PK
        string medical_record_num
        int age
        string gender
        string status
        timestamp created_at
    }

    DIAGNOSTIC_SESSION {
        string session_id PK
        string patient_id FK
        timestamp session_date
        string clinician_name
        string overall_status
    }

    SPEECH_RECORD {
        string speech_id PK
        string session_id FK
        float f0_mean
        float f0_std
        float hnr
        float jitter_local
        float jitter_rap
        float shimmer_local
        float shimmer_apq5
        string mfcc_vector_json
    }

    HANDWRITING_RECORD {
        string handwriting_id PK
        string session_id FK
        float stroke_width_mean
        float stroke_width_std
        float pressure_mean
        float glcm_contrast
        float glcm_energy
        float tremor_index
        float spectral_entropy
        string thumbnail_b64
    }

    BIOMARKER_RECORD {
        string biomarker_id PK
        string session_id FK
        float alpha_synuclein
        float dat_scan_sbr
        float dopamine_hva
        float snca_expression
        float lrrk2_expression
        float park7_dj1_expression
        float nfl_serum
        float il6_cytokine
        float uric_acid
    }

    FUSION_PROFILE {
        string fusion_id PK
        string session_id FK
        string raw_fused_vector_json
        string scaled_vector_json
        string selected_quantum_features_json
    }

    PREDICTION_RESULT {
        string prediction_id PK
        string session_id FK
        string primary_diagnosis
        float confidence_score
        float risk_percentage
        string risk_category
        string model_consensus_json
        string winning_model
    }

    QUANTUM_EVALUATION {
        string quantum_id PK
        string prediction_id FK
        int num_qubits
        string feature_map_type
        float entanglement_entropy
        string pauli_z_expectations_json
        string kernel_gram_sample_json
    }

    SHAP_EXPLANATION {
        string shap_id PK
        string prediction_id FK
        float base_value
        float total_displacement
        float speech_percentage
        float handwriting_percentage
        float biomarker_percentage
        string dominant_modality
        string top_features_json
        string clinical_narrative
    }

    CLINICAL_AUDIT_LOG {
        string log_id PK
        string session_id FK
        string action_type
        timestamp timestamp
        string user_agent
    }
```

---

## 8. Mathematical Formulations

### 8.1 Quantum Feature Map (ZZFeatureMap)
Given an $n$-dimensional classical feature vector $x = (x_1, \dots, x_n) \in \mathbb{R}^n$, the quantum state is prepared on $n$ qubits by applying $d$ repetitions of the unitary transformation:

$$\mathcal{U}_{\Phi(x)} = \left[ U_{\Phi(x)} H^{\otimes n} \right]^d$$

where $H^{\otimes n}$ denotes the tensor product of single-qubit Hadamard gates:

$$H = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$$

The parameterized diagonal unitary entangler $U_{\Phi(x)}$ is defined as:

$$U_{\Phi(x)} = \exp\left( i \sum_{j=1}^n \phi_j(x) Z_j + i \sum_{j < k}^n \phi_{jk}(x) Z_j Z_k \right)$$

where $Z_j$ represents the Pauli-Z operator acting on qubit $j$, and the non-linear feature encoding functions are chosen as:

$$\phi_j(x) = x_j$$

$$\phi_{jk}(x) = (\pi - x_j)(\pi - x_k)$$

### 8.2 Fidelity Quantum Kernel Function
The quantum kernel calculates the transition probability (fidelity) between the quantum states $|\psi(x_i)\rangle = \mathcal{U}_{\Phi(x_i)} |0^{\otimes n}\rangle$ and $|\psi(x_j)\rangle = \mathcal{U}_{\Phi(x_j)} |0^{\otimes n}\rangle$:

$$K(x_i, x_j) = |\langle \psi(x_i) | \psi(x_j) \rangle|^2 = \left| \langle 0^{\otimes n} | \mathcal{U}_{\Phi(x_i)}^\dagger \mathcal{U}_{\Phi(x_j)} | 0^{\otimes n} \rangle \right|^2$$

This kernel maps data into a $2^n$-dimensional complex projective Hilbert space $\mathbb{C}^{2^n}$, where linear classification corresponds to finding a separating hyperplane:

$$f(x) = \text{sign}\left( \sum_{i=1}^M \alpha_i y_i K(x_i, x) + b \right)$$

### 8.3 Shapley Attribution Decomposition
In cooperative game theory applied to machine learning, the marginal attribution $\phi_i$ of feature $i$ to the prediction $f(x)$ relative to the expected model base value $\mathbb{E}[f(x)]$ is defined by:

$$\phi_i(f, x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} \left[ f(S \cup \{i\}) - f(S) \right]$$

Modality attribution percentages are then aggregated across index partitions $M_k \subset F$:

$$\text{Attribution}(M_k) = \frac{\sum_{j \in M_k} |\phi_j|}{\sum_{m \in F} |\phi_m|} \times 100\%$$
