# 🧠 NeuroScan AI — Brain MRI Classifier

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://neuroscan-mri.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--V2--S-ee4c2c?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/Purpose-Research%20%26%20Education-amber)

An interactive deep learning web application for 2D Brain MRI classification and visual explainability. Built with **PyTorch (`EfficientNet-V2-S`)** and **Streamlit**, NeuroScan AI classifies axial, coronal, and sagittal MRI slices across four categories (**Glioma**, **Meningioma**, **Pituitary Tumour**, and **No Tumour**) while providing calibrated uncertainty estimation, **Grad-CAM++** localization, multi-slice series triage, and downloadable PDF research reports.

> ⚠️ **Medical Disclaimer:** This software is a **research and educational prototype**. It is **not** a cleared medical device and must **not** be used for clinical diagnosis, patient triage, or treatment decisions. All medical imaging must be interpreted by a qualified, board-certified radiologist. Do not upload identifiable patient health information (PHI).

---

## ✨ Key Features

* **Calibrated Multi-Class Inference:** Fine-tuned `EfficientNet-V2-S` backbone with post-hoc **temperature scaling** ($T$) and **confidence-threshold abstention**—flagging ambiguous scans as *Uncertain* rather than forcing unreliable predictions.
* **Test-Time Augmentation (TTA):** Evaluates both the original MRI slice and its horizontal anatomical mirror, averaging calibrated softmax probabilities for improved stability.
* **Grad-CAM++ Visual Interpretability:** Uses second-order gradient weighting to generate spatial attention heatmaps highlighting focal regions driving the model's prediction.
* **Multi-Slice Series Triage:** Supports batch uploads of multiple slices or `.zip` archives, automatically screening every slice and ranking the top highest-risk scans for priority review.
* **Clinical Imaging Controls:** Supports **JPG, PNG, and DICOM (`.dcm`)** files, interactive contrast/brightness radiological windowing sliders, and an automated non-MRI sanity filter.
* **Exportable PDF Research Reports:** Generates a self-contained `.pdf` diagnostic summary containing the preprocessed scan, Grad-CAM++ overlay, and calibrated probability distribution.

---

## 📊 Held-Out Test Set Benchmarks

Evaluated on the held-out test split with temperature scaling and confidence thresholding enabled:

| Metric | Score |
| :--- | :---: |
| **Overall Test Accuracy** | **95.44%** |
| **Accuracy (When Answered / Above Threshold)** | **96.39%** |
| **Coverage (Answered Fraction)** | **98.56%** |
| **False Negative Rate (Tumour → No Tumour)** | **2.75%** |

### Per-Class Sensitivity (Recall)
* **No Tumour:** `99.75%`
* **Pituitary Tumour:** `99.25%`
* **Meningioma:** `93.75%`
* **Glioma:** `89.00%`

---

## 🗂️ Project Structure

```text
neuroscan-ai/
├── .streamlit/
│   └── config.toml        # Custom dark medical-imaging UI theme
├── samples/               # Built-in sample MRI slices for 1-click demo testing
├── app.py                 # Streamlit web interface (Single Slice, Batch Triage, Benchmarks)
├── common.py              # Shared preprocessing, DICOM loader, TTA, and Grad-CAM++ logic
├── train.py               # Model training, temperature calibration, and evaluation script
├── model.pt               # Trained EfficientNet-V2-S weights, temperature, and threshold
├── metrics.json           # Held-out test metrics rendered in the Benchmarks tab
├── requirements.txt       # Python dependencies
└── README.md
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/hardiksood21/neuroscan-ai.git
   cd neuroscan-ai
   ```

2. **Create and activate a virtual environment:**
   * **Windows (PowerShell):**
     ```powershell
     py -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the web app:**
   ```bash
   streamlit run app.py
   ```

---

## ⚠️ Known Limitations & Failure Modes

1. **Dataset Bias & Split Leakage:** Trained on public benchmark Kaggle MRI datasets rather than prospective multi-hospital cohorts. Multiple 2D slices from the same patient may appear across training and test splits, which can inflate validation scores.
2. **2D Slice Scope:** Analyzes individual 2D slices rather than full 3D volumetric sequences (`T1`, `T1c`, `T2`, `FLAIR`).
3. **Closed-World Assumption:** Recognizes only four target classes. Unseen pathologies (e.g., ischemic stroke, metastases, demyelinating lesions, artifacts) will be forced onto one of the four outputs.
4. **Attention vs. Segmentation:** Grad-CAM++ visualizes spatial regions influencing the classifier's logit score—it is **not** a pixel-accurate tumour boundary segmentation mask.