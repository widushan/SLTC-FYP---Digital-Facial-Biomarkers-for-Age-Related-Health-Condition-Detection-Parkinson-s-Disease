<div align="center">

<img src="Web-App/NeuroVista.png" alt="NeuroVista Logo" width="420" />

<h3>Digital Facial Biomarkers for Age-Related Health Condition Detection — Parkinson's Disease</h3>

<p>
  <strong>A Multimodal Action-Unit Graph &amp; Biomedical Text-Prototype Framework for Non-Invasive Facial Video Screening of Parkinson's Disease</strong>
</p>

<p>
  <a href="https://www.cir.sltc.ac.lk">
    <img src="https://img.shields.io/badge/SLTC-CIR%20Research%20Lab-1e3a8a?style=for-the-badge" alt="SLTC CIR Research Lab" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Multimodal%20CNN--DGCN-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/PyTorch-PubMedBERT-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=for-the-badge&logo=openai&logoColor=white" alt="GPT-4o" />
  <img src="https://img.shields.io/badge/Flask-Web%20Screening%20App-0d9488?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
</p>

<p>
  <img src="https://img.shields.io/badge/Benchmark-YouTubePD%20(114%20Videos)-6366f1?style=flat-square" alt="YouTubePD" />
  <img src="https://img.shields.io/badge/Mean%20Fold%20Acc-74.4%25%20%C2%B1%2010.2%25-10b981?style=flat-square" alt="Accuracy" />
  <img src="https://img.shields.io/badge/PD%20Sensitivity-79.0%25-0284c7?style=flat-square" alt="Sensitivity" />
  <img src="https://img.shields.io/badge/PR--AUC-0.793-8b5cf6?style=flat-square" alt="PR-AUC" />
  <img src="https://img.shields.io/badge/Status-Academic%20Research%20Prototype-f59e0b?style=flat-square" alt="Research Prototype" />
</p>

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-targeted-facial-action-units">Action Units</a> •
  <a href="#-experimental-results">Results</a> •
  <a href="#-web-application">Web App</a> •
  <a href="#-getting-started">Quick Start</a> •
  <a href="#-documents--resources">Documents</a> •
  <a href="#-team--supervision">Team</a>
</p>

</div>

---

> [!CAUTION]
> **Research Prototype Disclaimer:** NeuroVista is an academic research prototype developed at the **Computational Intelligence and Robotics (CIR) Research Lab, Sri Lanka Technology Campus (SLTC)**. Results on the YouTubePD subset (114 videos) are preliminary, dataset-specific, and externally unvalidated. This system is **not** a clinically approved diagnostic device and must **not** be used for medical diagnosis or clinical decision-making.

---

## 🧠 Overview

**Parkinson's Disease (PD)** is the second most common neurodegenerative disorder worldwide, driven by progressive loss of dopaminergic neurons in the *substantia nigra pars compacta*. One of its earliest motor manifestations is **hypomimia** (*"masked face"*) — subtle reductions in spontaneous facial expressiveness, blink amplitude, smile excursion, and muscle coordination that are frequently missed during routine clinical observation.

Conventional AI screening pipelines suffer from two structural blind spots:
1. **Independent AU Treatment:** Facial Action Units (AUs) are modeled as isolated features, ignoring coordinated muscle co-activation (e.g., *AU06 + AU12* in a Duchenne smile, or *AU45 + AU07* around the eyelids).
2. **Purely Visual Reasoning:** Visual classifiers operate without grounding facial muscle activation patterns in domain-specific clinical knowledge.

**NeuroVista** addresses both gaps through a **six-stage multimodal deep learning framework** combining **spatial graph reasoning** over 18 FACS Action Units with **biomedical text-prototype cross-attention**, wrapped in a **real-time browser-based screening interface**.

<table>
  <tr>
    <td align="center" width="25%">
      <h3>🎭 18 FACS AUs</h3>
      <p>Local <code>64×64</code> AU patches + <code>128×128</code> global face context via OpenFace 2.2.0 &amp; MediaPipe</p>
    </td>
    <td align="center" width="25%">
      <h3>🕸️ Dynamic GCN</h3>
      <p>Per-frame cosine-similarity adjacency graph modeling coordinated facial muscle co-activation</p>
    </td>
    <td align="center" width="25%">
      <h3>🧬 DDCA &amp; CDCA</h3>
      <p>Dual 4-head cross-attention aligning visual patches with GPT-4o + PubMedBERT clinical prototypes</p>
    </td>
    <td align="center" width="25%">
      <h3>🛡️ Leakage-Free CV</h3>
      <p>Subject-independent 3×5-fold StratifiedGroupKFold × 3 seeds (45 models) with bootstrap CIs</p>
    </td>
  </tr>
</table>

---

## 🏗️ System Architecture

NeuroVista processes facial video frames through parallel **Vision** and **Textual Knowledge** streams, fuses them hierarchically via **Disentangled Dual Cross-Attention (DDCA)** and **Contextual Dual Cross-Attention (CDCA)**, and aggregates predictions across ensemble models and sampled frames.

```mermaid
flowchart TD
    V["Facial Video Input"] --> PRE["Face Detection & Alignment<br/>(OpenFace 2.2.0 / MediaPipe FaceMesh)"]

    PRE --> LOC["18 Local AU Patches<br/>(B × 18 × 64 × 64 × 3)"]
    PRE --> GLOB["Global Face Patch<br/>(B × 128 × 128 × 3)"]

    LOC --> TCNN["Shared 3-Block TimeDistributed CNN<br/>(16 → 32 → 64, BN, MaxPool, GAP, Drop 0.3)"]
    TCNN --> U["Local AU Features U<br/>(B × 18 × 64)"]

    GLOB --> GCNN["Global 3-Block CNN<br/>(16 → 32 → 64, BN, MaxPool, GAP, Drop 0.3)"]
    GCNN --> G["Global Face Vector G<br/>(B × 64)"]
    G --> GEXP["RepeatVector(18)<br/>G_expanded (B × 18 × 64)"]

    U --> DGCN["Dynamic Graph Conv Network (DGCN)<br/>A = softmax(Û · Ûᵀ × 5.0)<br/>U_graph = ReLU(U + W(AU))"]

    SEEDS["18 FACS AU Clinical Seeds"] --> GPT["GPT-4o (temp = 0.2)<br/>Healthy & Parkinsonian Descriptions"]
    GPT --> BERT["PubMedBERT (768-D CLS)<br/>+ 3-Layer, 8-Head Transformer"]
    BERT --> PROTO["L2-Normalized Text Prototypes<br/>Z_h, Z_pd (18 × 512)"]
    PROTO --> TPROJ["Dual Text Projections<br/>Dense(64, ReLU) → Z_loc, Z_glob"]

    U --> DDCA["DDCA (Bidirectional 4-Head MHA)<br/>U ↔ Z_loc"]
    TPROJ --> DDCA
    GEXP --> CDCA["CDCA (Unidirectional 4-Head MHA)<br/>G_expanded → Z_glob"]
    TPROJ --> CDCA

    DDCA --> IFUSE["Concat [D, C] → Dense(64, ReLU)<br/>interact_fusion + GAP1D (64-D)"]
    CDCA --> IFUSE

    IFUSE --> FUSED["Late Multimodal Fusion (192-D)<br/>GAP(interact_fusion) ⊕ GAP(U_graph) ⊕ G"]
    DGCN --> FUSED
    G --> FUSED

    FUSED --> HEAD["BatchNorm → Dense(64) → Dense(64, L2=1e-4)<br/>Dropout(0.4) → Dense(1, Sigmoid)"]
    HEAD --> ENS["Ensemble Soft Voting & Frame Averaging<br/>Confidence = max(0, 1 − 2σ)"]
    ENS --> OUT["Prediction: Healthy vs. Parkinson's"]

    style V fill:#eff6ff,stroke:#2563eb,stroke-width:2px,color:#0f172a
    style DGCN fill:#eef2ff,stroke:#4f46e5,stroke-width:2px,color:#0f172a
    style GPT fill:#f5f3ff,stroke:#7c3aed,stroke-width:2px,color:#0f172a
    style BERT fill:#f5f3ff,stroke:#7c3aed,stroke-width:2px,color:#0f172a
    style DDCA fill:#ecfeff,stroke:#0891b2,stroke-width:2px,color:#0f172a
    style CDCA fill:#ecfeff,stroke:#0891b2,stroke-width:2px,color:#0f172a
    style OUT fill:#ecfdf5,stroke:#059669,stroke-width:2px,color:#0f172a
```

### Core Architectural Components

| Stage | Module | Specification |
| :--- | :--- | :--- |
| **1. Visual Encoding** | Shared Local CNN & Global CNN | 3 blocks (`Conv2D(16→32→64)`, `3×3`, BatchNorm, `2×2` MaxPool, GAP, Dropout `0.3`) producing `U ∈ ℝ^(B×18×64)` and `G ∈ ℝ^(B×64)` |
| **2. Spatial AU Graph** | Dynamic Graph Convolutional Network (`DGCN`) | Fully connected 18-node graph with frame-specific cosine similarity adjacency `A = softmax(ÛÛᵀ × 5.0)` and residual update `U_upd = ReLU(U + W(AU))` |
| **3. Biomedical Semantics** | GPT-4o + PubMedBERT + Transformer | 18 healthy + 18 Parkinsonian quantitative AU descriptions encoded via `BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, contextualized by a 3-layer, 8-head Transformer, L2-normalized to `Z_h, Z_pd ∈ ℝ^(18×512)` |
| **4. Cross-Modal Fusion** | `DDCA` & `CDCA` | 4-head Multi-Head Attention (`key_dim=64`); DDCA performs bidirectional local vision ↔ text interaction, CDCA performs global context → text querying, fused with `U_graph` and `G` into a `192-D` vector |
| **5. Two-Phase Training** | Progressive Unfreezing | **Phase 1 (Epochs 1–30):** Text projections frozen (`LR = 1e-4`). **Phase 2 (Epochs 31–150):** Full joint fine-tuning (`LR = 5e-5`, ReduceLROnPlateau patience `7`, EarlyStopping patience `35`) |

---

## 🎭 Targeted Facial Action Units

NeuroVista tracks **18 canonical Facial Action Coding System (FACS)** units linked to Parkinsonian hypomimia (`au_order.json`).

<details>
<summary><strong>Click to expand all 18 Facial Action Units &amp; clinical hypomimia relevance</strong></summary>
<br />

| Group | AU Code | Action Unit Name | Underlying Facial Muscle(s) | Hypomimia / Clinical Relevance |
| :---: | :---: | :--- | :--- | :--- |
| **Upper Face** | `AU01` | Inner Brow Raiser | Frontalis (*medial*) | Reduced medial brow excursion & forehead furrowing |
| **Upper Face** | `AU02` | Outer Brow Raiser | Frontalis (*lateral*) | Diminished lateral brow lift amplitude |
| **Upper Face** | `AU04` | Brow Lowerer | Corrugator & depressor supercilii | Early hypomimia marker; dampened glabellar dynamics |
| **Upper Face** | `AU05` | Upper Lid Raiser | Levator palpebrae superioris | Altered palpebral aperture ("staring" appearance) |
| **Upper Face** | `AU06` | Cheek Raiser | Orbicularis oculi (*orbital*) | Impaired Duchenne smile co-activation with `AU12` |
| **Upper Face** | `AU07` | Lid Tightener | Orbicularis oculi (*palpebral*) | Reduced lower eyelid tightening & periocular mobility |
| **Upper Face** | `AU45` | Blink | Orbicularis oculi (*full closure*) | Classic early biomarker; spontaneous blink rate & closure excursion drop |
| **Mid / Lower Face** | `AU09` | Nose Wrinkler | Levator labii superioris alaeque nasi | Attenuated nasal bridge & wing movement |
| **Mid / Lower Face** | `AU10` | Upper Lip Raiser | Levator labii superioris | Flattened nasolabial fold elevation |
| **Mid / Lower Face** | `AU12` | Lip Corner Puller | Zygomaticus major | Severely diminished smile amplitude & symmetry |
| **Mid / Lower Face** | `AU14` | Dimpler | Buccinator | Reduced lateral cheek compression |
| **Mid / Lower Face** | `AU15` | Lip Corner Depressor | Depressor anguli oris | Dampened downward oral commissure modulation |
| **Mid / Lower Face** | `AU17` | Chin Raiser | Mentalis | Diminished chin boss upward excursion |
| **Mid / Lower Face** | `AU20` | Lip Stretcher | Risorius, platysma | Reduced horizontal lip stretch |
| **Mid / Lower Face** | `AU23` | Lip Tightener | Orbicularis oris | Elevated resting perioral rigidity |
| **Mid / Lower Face** | `AU24` | Lip Pressor | Orbicularis oris | Chronic resting tone compressing dynamic range |
| **Mid / Lower Face** | `AU25` | Lips Part | Depressor labii / orbicularis relaxation | Reduced oral separation during expression/speech |
| **Mid / Lower Face** | `AU26` | Jaw Drop | Masseter relaxation, digastric | Masticatory rigidity reducing jaw opening range |

</details>

---

## 📊 Experimental Results

Evaluated on the **YouTubePD** benchmark subset (**114 videos**: 57 Healthy, 57 Parkinson's) using a **leakage-controlled, subject-independent 3×5-fold `StratifiedGroupKFold`** protocol (15 outer folds × 3 random seeds = **45 trained models**) with 2,000-resample subject-level bootstrap 95% confidence intervals.

### 1. Video-Level Classification & Screening Metrics

| Metric | Value | 95% Subject-Bootstrap CI / Notes |
| :--- | :---: | :--- |
| **Mean Fold Accuracy (15 folds)** | **74.4% ± 10.2%** | Range: `50.0% – 75.9%` across 15 folds |
| **Aggregated Out-of-Fold Accuracy** | **72.3% – 74.4%** | `95% CI: 50.0% – 78.0%` (Table IV) / Macro F1: `0.75` (Table III) |
| **Parkinson's Sensitivity (Recall)** | **0.79 (79.0%)** | `45 / 57` PD videos correctly identified (`Precision: 0.73`, `F1: 0.76`) |
| **Healthy Specificity (Recall)** | **0.70 (70.2%)** | `40 / 57` Healthy videos correctly identified (`Precision: 0.77`, `F1: 0.73`) |
| **ROC-AUC** | **0.702** | `95% CI: 0.551 – 0.820` |
| **PR-AUC (PD Class)** | **0.793** | `95% CI: 0.505 – 0.856` |
| **Brier Score / ECE (10 bins)** | **0.225 / 0.232** | Calibration diagnostics (`95% CI: 0.185–0.276` / `0.155–0.349`) |

### 2. Baseline Comparisons (Identical Subject-Grouped 3×5-Fold Protocol)

| Method | Mean Fold Accuracy (SD) | PD Recall | PD Precision |
| :--- | :---: | :---: | :---: |
| Logistic Regression (36 AU stats) | `65.8% ± 8.1%` | `0.68` | `0.66` |
| XGBoost (36 AU stats) | `67.5% ± 7.9%` | `0.70` | `0.67` |
| CNN Backbone Only (no DGCN / text) | `69.4% ± 10.1%` | `0.71` | `0.69` |
| **NeuroVista (Both/Both Routing)** | **`74.4% ± 10.2%`** | **`0.79`** | **`0.73`** |

<details>
<summary><strong>🔬 Prototype Routing &amp; Text-Branch Ablation Study (Transparency Note)</strong></summary>
<br />

| Configuration | Fold Acc. (Mean ± SD) | Agg. Acc. | ROC-AUC | PR-AUC | Sensitivity | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Both/both (proposed)** | `74.4% ± 10.2%` | `72.3%` | `0.702` | `0.793` | `0.790` | `0.700` |
| PD/PD routing | `73.6% ± 11.0%` | `74.0%` | `0.688` | `0.667` | `0.614` | `0.667` |
| Healthy/healthy routing | `74.0% ± 10.7%` | `73.2%` | `0.702` | `0.667` | `0.596` | `0.667` |
| Identical prototypes* | `73.4% ± 9.2%` | `74.9%` | `0.697` | `0.660` | `0.614` | `0.684` |
| Shuffled text* | `74.7% ± 12.2%` | `75.8%` | `0.694` | `0.651` | `0.614` | `0.702` |
| Random fixed prototypes* | `71.7% ± 8.5%` | `72.3%` | `0.664` | `0.646` | `0.579` | `0.667` |

> *Rows marked `*` were evaluated under `pd_healthy` routing. Paired fold-level tests between configurations are not statistically significant (`p = 0.17–0.94`), indicating that on this 114-video dataset the isolated benefit of PubMedBERT biomedical semantics over learnable fixed prototypes remains an open question for larger external cohorts.*

</details>

### 3. Training Dynamics & Evaluation Visuals

<table>
  <tr>
    <td align="center" width="50%">
      <img src="Web-App/train_val_accuracy.jpg" alt="Training vs Validation Accuracy" width="100%" />
      <br /><sub><b>Training vs. Validation Accuracy</b> — Steady convergence across epochs toward 74.4% mean CV accuracy.</sub>
    </td>
    <td align="center" width="50%">
      <img src="Web-App/loss_curve.jpg" alt="Training vs Validation Loss" width="100%" />
      <br /><sub><b>Two-Phase Binary Cross-Entropy Loss</b> — Smooth joint fine-tuning after unfreezing text projections at epoch 30.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="Web-App/fusion_metrix.png" alt="Confusion Matrix" width="100%" />
      <br /><sub><b>Confusion Matrix (114 Videos)</b> — 45/57 PD Sensitivity &amp; 40/57 Healthy Specificity.</sub>
    </td>
    <td align="center" width="50%">
      <img src="Web-App/accuracy_report.png" alt="Classification Report" width="100%" />
      <br /><sub><b>Fold-Level Classification Report</b> — Precision, Recall, and F1-Score summary across both classes.</sub>
    </td>
  </tr>
</table>

---

## 💻 Web Application

NeuroVista includes a full browser-based research demonstration (`Web-App/app.py` + `Web-App/index.html`) built with **Flask**, **MediaPipe FaceMesh**, **OpenCV**, **FFmpeg**, and **TensorFlow/Keras**.

### Key Features
- **Dual Video Input Modes:** Live **Webcam Recording** (automatic WebM → MP4 transcoding via `ffmpeg` + warmup frame skipping) and **Video File Upload** (up to 200 MB).
- **Smart Frame Selection:** Scores candidate frames via `Laplacian sharpness × frontal face width` to avoid motion blur and off-angle distortion.
- **Ensemble Soft Voting:** Loads all `.weights.h5` ensemble checkpoints in `Web-App/weights/` (or runs in graceful Demo Mode if weights are omitted) and computes ensemble agreement confidence `max(0, 1 − 2σ)`.
- **Explainable AU Feedback:** Highlights analyzed face capture alongside clinical FACS Action Unit notes.

<div align="center">
  <img src="Web-App/UIs/Web%20Interface.png" alt="NeuroVista Web Interface" width="92%" />
  <br /><sub><b>NeuroVista Screening Portal</b> — Landing dashboard with live webcam capture and video upload modules.</sub>
</div>

<br />

<table>
  <tr>
    <td align="center" width="50%">
      <img src="Web-App/UIs/Healthy%20Detection.png" alt="Healthy Detection Result" width="100%" />
      <br /><sub><b>Healthy Classification View</b> — Displays analyzed face snapshot and baseline screening summary.</sub>
    </td>
    <td align="center" width="50%">
      <img src="Web-App/UIs/Parkinson%20Detection.png" alt="Parkinson Detection Result" width="100%" />
      <br /><sub><b>Parkinson's Detection View</b> — Flags hypomimia indicators with FACS Action Unit clinical notes.</sub>
    </td>
  </tr>
</table>

---

## 🛠️ Technology Stack

| Layer | Technologies | Role in NeuroVista |
| :--- | :--- | :--- |
| **Facial Biomarkers** | `OpenFace 2.2.0`, `MediaPipe FaceMesh`, `OpenCV` | 68/468 facial landmark detection, AU intensity extraction, `64×64` local AU & `128×128` global face cropping |
| **Deep Learning** | `TensorFlow`, `Keras` | `TimeDistributed` CNN backbones, `DynamicGraphConv`, `DDCA`, `CDCA`, two-phase training & ensemble inference |
| **Biomedical NLP & LLM** | `OpenAI GPT-4o`, `Hugging Face Transformers`, `PubMedBERT`, `PyTorch` | Quantitative clinical AU description generation & 3-layer Transformer contextualized text prototypes |
| **Evaluation & Stats** | `scikit-learn`, `SciPy`, `NumPy`, `Pandas`, `Matplotlib`, `Seaborn` | `StratifiedGroupKFold`, subject-level bootstrap CIs, paired *t*-test / Wilcoxon / Cohen's *d*, curves & plots |
| **Web Platform** | `Flask`, `Flask-CORS`, `HTML5 / CSS3 / Vanilla JS`, `FFmpeg`, `h5py` | REST API (`/analyze`, `/status`), webcam recording, video transcoding, and interactive screening UI |

---

## 📁 Repository Structure

```text
SLTC-FYP---Digital-Facial-Biomarkers-for-Age-Related-Health-Condition-Detection-Parkinson-s-Disease/
│
├── Documents/
│   ├── Parkinson’s Disease Detection Journal.pdf              # Full IEEE-format research paper
│   └── NeuroVista_External_Presentation_CIR_Template_v2.pptx  # SLTC CIR Lab VIVA Voce presentation
│
├── Web-App/
│   ├── app.py                         # Flask inference server (MediaPipe + Keras ensemble + /analyze API)
│   ├── index.html                     # Responsive frontend UI (webcam capture & video upload)
│   ├── NeuroVista.png                 # Official NeuroVista brand logo
│   ├── webbg.png                      # Web hero background artwork
│   ├── train_val_accuracy.jpg         # Training vs. validation accuracy curve
│   ├── loss_curve.jpg                 # Two-phase binary cross-entropy loss curve
│   ├── fusion_metrix.png              # Aggregated confusion matrix
│   ├── accuracy_report.png            # 5-fold classification report snapshot
│   └── UIs/
│       ├── Web Interface.png          # Landing page screenshot
│       ├── Healthy Detection.png      # Healthy prediction output screenshot
│       └── Parkinson Detection.png    # Parkinson's prediction + AU clinical notes screenshot
│
├── generate_llm_descriptions.py       # Stage 1: GPT-4o healthy & Parkinsonian clinical AU generation
├── contextualize_text_embeddings.py   # Stage 2: PubMedBERT + 3-layer Transformer → (18, 512) embeddings
├── extract_au_patches.py              # Stage 3: OpenFace 2.2.0 68-landmark AU & global face cropping
├── generate_subject_map.py            # Leakage-safe patient/subject ID mapping builder
├── train_fusion_model.py              # Stage 4: 3×5-fold × 3-seed training, routing & ablation suite
├── compute_significance.py            # Paired t-test, Wilcoxon signed-rank & Cohen's d significance audit
│
├── au_order.json                      # Canonical ordering of the 18 tracked FACS Action Units
├── au_descriptions.json               # Pre-generated GPT-4o clinical AU descriptions
├── subject_map.csv                    # Subject-to-video mapping for leakage-free grouped CV
├── text_embeddings_healthy.npy        # Contextualized healthy AU text prototypes (18 × 512)
├── text_embeddings_parkinson.npy      # Contextualized Parkinsonian AU text prototypes (18 × 512)
└── text_embeddings.npy                # Combined fallback embeddings
```

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10+** (recommended: virtual environment `venv` / `conda`)
- **OpenFace 2.2.0** (only required if re-extracting AU patches from raw videos)
- **FFmpeg** on system `PATH` (recommended for WebM webcam transcoding in the web app)
- **OpenAI API Key** (only required if regenerating `au_descriptions.json` via GPT-4o)

### 1. Clone & Configure Environment

```bash
git clone https://github.com/widushan/SLTC-FYP---Digital-Facial-Biomarkers-for-Age-Related-Health-Condition-Detection-Parkinson-s-Disease.git
cd SLTC-FYP---Digital-Facial-Biomarkers-for-Age-Related-Health-Condition-Detection-Parkinson-s-Disease

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install tensorflow torch transformers openai python-dotenv opencv-python mediapipe flask flask-cors h5py numpy pandas scikit-learn scipy matplotlib seaborn tqdm
```

Create a `.env` file in the repository root (ignored by `.gitignore`) if regenerating LLM descriptions:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 2. Run the Research Pipeline

> Pre-generated `au_descriptions.json`, `text_embeddings_healthy.npy`, `text_embeddings_parkinson.npy`, and `subject_map.csv` are already included in the repository.

```bash
# Stage 1 (Optional): Generate clinical AU descriptions using GPT-4o
python generate_llm_descriptions.py

# Stage 2 (Optional): Encode & contextualize embeddings with PubMedBERT + 3-Layer Transformer
python contextualize_text_embeddings.py

# Stage 3: Extract 18 local AU patches + global face patches via OpenFace 2.2.0
python extract_au_patches.py

# Stage 4: Train multimodal fusion model (supports ABLATION_MODE & PROTOTYPE_ROUTING env vars)
# Modes: full | random_fixed | shuffled_text | identical_prototypes
# Routings: both_both | pd_healthy | pd_pd | healthy_healthy
PROTOTYPE_ROUTING=both_both ABLATION_MODE=full python train_fusion_model.py

# Stage 5: Verify statistical significance across aligned folds
python compute_significance.py
```

### 3. Launch the Web Application

Place your trained `.weights.h5` ensemble files inside `Web-App/weights/` (and copy `text_embeddings_healthy.npy`, `text_embeddings_parkinson.npy`, and `au_descriptions.json` into `Web-App/` or `Web-App/embeddings/`), then launch:

```bash
cd Web-App
python app.py
```

Open your browser at **`http://127.0.0.1:5050`**.
*(If no `.weights.h5` files are found, the app starts cleanly in **Demo Mode** so you can still test the full UI and face-detection flow.)*

---

## 🧩 Engineering Challenges & Solutions

| Challenge | NeuroVista Solution |
| :--- | :--- |
| **Small Dataset & Overfitting (114 Videos)** | Leakage-audited `3×5-fold` subject-grouped CV + 3-seed soft-voting ensemble, L2 regularization (`1e-4`), Dropout (`0.3` / `0.4`), and early stopping |
| **Micro-Movements vs. Global Expression** | Dual-stream encoder fusing 18 localized `64×64` AU patches (via `DGCN`) with a `128×128` global face context stream |
| **Clinical Grounding of Visual Features** | Dual class-conditioned biomedical prototypes (`GPT-4o` + `PubMedBERT`) fused through `DDCA` and `CDCA` multi-head cross-attention |
| **Cross-Modal Feature Scale Mismatch** | L2-normalized text prototypes, Batch Normalization across visual & fused streams, and two-phase frozen→unfrozen training |
| **Multi-Patch Computational Cost** | Parameter sharing across all 18 local AU patches via `TimeDistributed` CNN wrapping |

---

## 📄 Documents & Resources

| Document | Format | Description |
| :--- | :---: | :--- |
| [**NeuroVista Research Paper**](Documents/Parkinson%E2%80%99s%20Disease%20Detection%20Journal.pdf) | `PDF` | *NeuroVista: A Multimodal Action-Unit Graph and Text-Prototype Framework for Frame-Based Screening of Parkinson's Disease from Facial Video* — Full methodology, equations, ablations, baselines, and ethics statement |
| [**VIVA Voce Presentation**](Documents/NeuroVista_External_Presentation_CIR_Template_v2.pptx) | `PPTX` | *SLTC CIR Research Lab Final Presentation* — Literature review matrix, system workflow, visual results, challenges, and individual contributions |

---

## 👥 Team & Supervision

Developed at the **Department of Telecommunications Engineering & Computational Intelligence and Robotics (CIR) Research Lab**, **Sri Lanka Technology Campus (SLTC), Padukka, Sri Lanka**.

| Role | Name | Focus & Contributions | Contact |
| :--- | :--- | :--- | :--- |
| **Researcher & AI/ML Lead** | **Pasindu Widushan** *(C.A.P.K. Widushan)* | Multimodal architecture design (`DGCN`, `DDCA`/`CDCA`), OpenFace feature extraction, GPT-4o/PubMedBERT pipeline, training & ablation analysis | `22ug1-0729@sltc.ac.lk` |
| **Researcher & Frontend Lead** | **Sewmini Fernando** *(C.S.F.P. Pulle)* | Web UI/UX design, live webcam recording & upload workflows, frontend–backend API integration, testing & documentation | `22ug1-0271@sltc.ac.lk` |
| **Supervisor** | **Mr. Kasun Herath** *(H.M.K.K.M.B. Herath)* | Primary research supervision, CIR Research Lab | `kasunkh@sltc.ac.lk` |
| **Co-Supervisor** | **Dr. Lasith Yasakethu** *(S.L.P. Yasakethu)* | Research co-supervision, CIR Research Lab | `Lasithy@sltc.ac.lk` |
| **Research Collaborator** | **Mr. S.M.U.S. Samarakoon** | CIR Research Lab mentorship & review | `udayangasasanga@sltc.ac.lk` |

---

## 📚 Citation & Acknowledgements

If you reference **NeuroVista** in your academic work, please cite:

```bibtex
@article{widushan2026neurovista,
  title   = {NeuroVista: A Multimodal Action-Unit Graph and Text-Prototype Framework for Frame-Based Screening of Parkinson's Disease from Facial Video},
  author  = {Widushan, C. A. P. K. and Pulle, C. S. F. P. and Samarakoon, S. M. U. S. and Herath, H. M. K. K. M. B. and Yasakethu, S. L. P.},
  journal = {Sri Lanka Technology Campus — Computational Intelligence and Robotics (CIR) Research Lab},
  year    = {2026}
}
```

**Dataset Acknowledgement:** Experiments use the publicly available **YouTubePD** benchmark (*Xu et al., NeurIPS 2023 Datasets and Benchmarks Track*) strictly for non-commercial academic research.

---

<div align="center">
  <sub>Built with purpose at <b>CIR Research Lab, Sri Lanka Technology Campus (SLTC)</b> • <i>NeuroVista</i></sub>
</div>
