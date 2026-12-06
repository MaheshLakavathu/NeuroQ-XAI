# NeuroQ-XAI: Public Dataset Sources & Acquisition Guide

NeuroQ-XAI leverages three distinct multimodal data repositories to benchmark Speech, Handwriting, and Molecular Biomarkers.

---

## 1. Speech Modality: UCI Machine Learning Repository
### **Parkinson's Disease Classification & Telemonitoring Datasets**
- **Repository**: [UCI Machine Learning Repository - Parkinson's Disease Classification Dataset](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification)
- **Alternate Source**: [UCI Parkinson's Dataset (Oxford)](https://archive.ics.uci.edu/dataset/174/parkinsons)
- **Description**:
  - Contains sustained vowel phonations (`/a/`, `/o/`) recorded from 188 patients with Parkinson's Disease (107 men, 81 women) and 64 healthy controls.
  - Acoustic measurements:
    - Fundamental frequency metrics ($F_0$ mean, std, maximum, minimum)
    - Jitter variations (local, absolute, RAP, PPQ5, DDP)
    - Shimmer variations (local, dB, APQ3, APQ5, APQ11, DDA)
    - Harmonic-to-Noise Ratio (HNR) and Noise-to-Harmonic Ratio (NHR)
    - 13 Mel-Frequency Cepstral Coefficients (MFCCs) and recurrence period density entropy (RPDE).
- **Format**: `.csv` tabular extracted features and raw `.wav` voice recordings.

---

## 2. Handwriting Modality: Kaggle & PaHaW Datasets
### **Parkinson's Disease Spiral and Wave Drawings Dataset**
- **Repository**: [Kaggle - Parkinson's Drawing Dataset (Spiral & Wave)](https://www.kaggle.com/datasets/kmader/parkinsons-drawings)
- **Alternate Benchmark**: [PaHaW (Parkinson's Disease Handwriting Database)](https://bdml.it.vutbr.cz/databases/pahaw)
- **Description**:
  - High-resolution dynamic and static images of Archimedean spirals and sinusoidal wave patterns drawn by Parkinsonian patients and age-matched healthy subjects.
  - Captures cardinal motor symptoms:
    - Resting & action tremor (4–8 Hz involuntary oscillation along stroke curves)
    - Micrographia (progressive shrinkage in writing size and stroke trajectory)
    - Bradykinesia & rigidity (pen-down pressure deceleration, irregular stroke width variance).
- **Format**: PNG / JPEG 256x256 image pairs for training and evaluation.

---

## 3. Molecular Biomarker Modality: NCBI GEO & PPMI
### **Gene Expression Omnibus (GEO) & Parkinson's Progression Markers Initiative (PPMI)**
- **Repository 1**: [NCBI GEO Dataset - GSE6613 (Whole Blood Gene Expression in Parkinson's)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE6613)
- **Repository 2**: [NCBI GEO Dataset - GSE20141 (Substantia Nigra Gene Expression Profiling)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20141)
- **Repository 3**: [PPMI - Parkinson's Progression Markers Initiative Data Portal](https://www.ppmi-info.org/access-data-specimens/download-data)
- **Description**:
  - Multicenter prospective observational longitudinal data containing:
    - **Cerebrospinal Fluid (CSF) & Blood Biomarkers**: Oligomeric $\alpha$-synuclein, Neurofilament Light Chain (NfL), total tau, amyloid-$\beta_{1-42}$.
    - **DaTscan SPECT Neuroimaging**: Striatal Binding Ratio (SBR) measuring striatal dopamine transporter density in caudate and putamen.
    - **Metabolomics & Cytokines**: Homovanillic acid (HVA), DOPAC, Interleukin-6 (IL-6), TNF-$\alpha$, and serum urate.
    - **Targeted Gene Expression Microarrays**: *SNCA*, *LRRK2*, *PARK7* (*DJ-1*), *PINK1*, *GBA*, and *PRKN*.
- **Format**: Series matrix TSV/CSV and clinical tabular sheets.

---

## Quick Acquisition Script
To automatically download and structure these datasets into the NeuroQ-XAI directory:

```bash
# Run the acquisition helper from the project root:
python data/download_datasets.py
```
*(Sample synthetic datasets mirroring exact statistical distributions are pre-generated in `data/` for immediate offline testing).*
