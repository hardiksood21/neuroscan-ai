import datetime
import io
import json
import tempfile
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch
from fpdf import FPDF
from PIL import Image

from common import (
    CLASSES,
    apply_windowing,
    build_model,
    crop_brain,
    gradcam_plus_plus,
    load_medical_image,
    looks_like_mri,
    predict_with_tta,
    to_tensor,
)

HERE = Path(__file__).parent
SAMPLES_DIR = HERE / "samples"

LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No tumour pattern found",
    "pituitary": "Pituitary tumour",
}

DESCRIPTIONS = {
    "glioma": "Tumour arising from glial cells in the brain or spine.",
    "meningioma": "Tumour arising from the meninges (membranes surrounding the brain).",
    "notumor": "No focal tumour signature detected. Does NOT rule out pathology.",
    "pituitary": "Abnormal growth detected in the pituitary gland region.",
}

st.set_page_config(
    page_title="NeuroScan AI | Brain MRI Research Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .disclaimer-box {
        background-color: rgba(245, 158, 11, 0.12);
        border-left: 4px solid #f59e0b;
        padding: 0.85rem 1rem;
        border-radius: 6px;
        margin-bottom: 1.2rem;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    saved = torch.load(HERE / "model.pt", map_location="cpu")
    model = build_model()
    model.load_state_dict(saved["state_dict"])
    model.eval()
    metrics_path = HERE / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return model, float(saved["temperature"]), float(saved["threshold"]), metrics


def generate_pdf_report(
    filename: str,
    pred_label: str,
    confidence: float,
    uncertain: bool,
    tta_enabled: bool,
    probs_dict: dict,
    orig_img: Image.Image,
    overlay_img: Image.Image,
) -> bytes:
    """Generates a self-contained PDF diagnostic research report using fpdf2."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "NeuroScan AI - Brain MRI Classification Report", ln=True)
    pdf.set_font("Helvetica", "", 10)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.cell(0, 6, f"Scan File: {filename}   |   Generated: {ts}   |   TTA: {'Enabled' if tta_enabled else 'Off'}", ln=True)
    pdf.ln(3)

    # Disclaimer banner
    pdf.set_fill_color(254, 243, 199)
    pdf.set_text_color(146, 64, 14)
    pdf.set_font("Helvetica", "B", 9)
    pdf.multi_cell(
        0,
        5,
        "RESEARCH & EDUCATIONAL PROTOTYPE: Not a medical device and not a clinical diagnosis. "
        "All real medical imaging must be interpreted by a qualified radiologist.",
        fill=True,
    )
    pdf.set_text_color(15, 23, 42)
    pdf.ln(5)

    # Primary Inference Summary
    pdf.set_font("Helvetica", "B", 12)
    status = f"UNCERTAIN (Below Reliability Threshold - {confidence:.1%})" if uncertain else f"{pred_label} ({confidence:.1%})"
    pdf.cell(0, 8, f"Primary Model Output: {status}", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Calibrated softmax probability via temperature scaling. Reflects model certainty, not clinical risk.", ln=True)
    pdf.ln(4)

    # Embed Preprocessed & Grad-CAM++ Images
    with tempfile.TemporaryDirectory() as tmpdir:
        orig_path = Path(tmpdir) / "orig.png"
        cam_path = Path(tmpdir) / "cam.png"
        orig_img.save(orig_path)
        overlay_img.save(cam_path)

        y_img = pdf.get_y()
        pdf.image(str(orig_path), x=20, y=y_img, w=75)
        pdf.image(str(cam_path), x=115, y=y_img, w=75)
        pdf.set_y(y_img + 78)

        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(95, 5, "Preprocessed Input (300x300)", align="C")
        pdf.cell(95, 5, "Grad-CAM++ Attention Overlay", align="C", ln=True)
        pdf.ln(6)

    # Probability Breakdown Table
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Class Probability Distribution", ln=True)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(120, 8, "Diagnostic Class", border=1, fill=True)
    pdf.cell(60, 8, "Calibrated Probability", border=1, fill=True, ln=True)

    pdf.set_font("Helvetica", "", 10)
    for cls_key, prob in sorted(probs_dict.items(), key=lambda x: x[1], reverse=True):
        pdf.cell(120, 8, LABELS[cls_key], border=1)
        pdf.cell(60, 8, f"{prob:.2%}", border=1, ln=True)

    return bytes(pdf.output())


model, temperature, default_threshold, metrics = load_artifacts()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Inference & Imaging")
    use_tta = st.toggle(
        "Test-Time Augmentation (TTA)",
        value=True,
        help="Averages predictions across original + horizontally mirrored scan for higher accuracy & stability.",
    )
    bypass_mri_check = st.checkbox(
        "Bypass greyscale MRI filter",
        value=False,
        help="Enable if a valid scan is rejected due to colour annotations.",
    )

    st.divider()
    st.subheader("🪟 Radiological Windowing")
    contrast = st.slider("Window Contrast", min_value=0.5, max_value=2.0, value=1.0, step=0.05)
    brightness = st.slider("Window Brightness", min_value=0.5, max_value=2.0, value=1.0, step=0.05)

    st.divider()
    st.subheader("🔥 Grad-CAM++ Overlay")
    alpha = st.slider("Heatmap Opacity", min_value=0.1, max_value=0.8, value=0.4, step=0.05)
    cmap_name = st.selectbox("Heatmap Colormap", ["jet", "inferno", "viridis", "magma"], index=0)

    st.divider()
    st.markdown(
        f"**Model Specs**\n"
        f"- Backbone: `EfficientNet-V2-S`\n"
        f"- Explainability: `Grad-CAM++`\n"
        f"- Temp. Scaling ($T$): `{temperature:.2f}`\n"
        f"- Abstain Threshold: `{default_threshold:.0%}`"
    )

# --- Main Header ---
st.title("🧠 NeuroScan AI — Brain MRI Classifier")
st.markdown(
    '<div class="disclaimer-box"><strong>Research & Educational Prototype:</strong> '
    "This tool is <strong>not a medical device</strong> and does not provide medical diagnoses. "
    "All clinical imaging must be interpreted by a board-certified radiologist. Do not upload identifiable patient data (PHI).</div>",
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_metrics, tab_about = st.tabs(
    ["🔬 Single Slice Analyzer", "📚 Multi-Slice Series Triage", "📊 Model Benchmarks", "ℹ️ Architecture & Limits"]
)

# ==========================================
# TAB 1: SINGLE SLICE ANALYZER
# ==========================================
with tab_single:
    col_up, col_sample = st.columns([2, 1])
    with col_up:
        upload = st.file_uploader(
            "Upload one brain MRI slice (JPG, PNG, or DICOM .dcm)",
            type=["jpg", "jpeg", "png", "dcm"],
            key="single_uploader",
        )

    sample_choice = None
    with col_sample:
        sample_files = sorted(SAMPLES_DIR.glob("*.*")) if SAMPLES_DIR.exists() else []
        if sample_files:
            selected_name = st.selectbox(
                "Or try a built-in sample scan:",
                ["None"] + [f.name for f in sample_files],
            )
            if selected_name != "None":
                sample_choice = SAMPLES_DIR / selected_name
        else:
            st.info("Add sample MRI images into `samples/` for 1-click testing.")

    active_file = upload if upload is not None else sample_choice

    if active_file is not None:
        try:
            original = load_medical_image(active_file)
        except Exception as e:
            st.error(f"Could not read image file: {e}")
            st.stop()

        if not bypass_mri_check and not looks_like_mri(original):
            st.error(
                "This image does not resemble a greyscale MRI slice. "
                "Toggle **Bypass greyscale MRI filter** in the sidebar to override."
            )
            st.stop()

        # Model sees clean cropped MRI; display image applies interactive windowing
        clean_cropped = crop_brain(original)
        display_cropped = apply_windowing(clean_cropped, contrast=contrast, brightness=brightness)

        probs = predict_with_tta(model, clean_cropped, temperature=temperature, use_tta=use_tta)
        k = int(probs.argmax())
        top_prob = float(probs[k])
        is_uncertain = top_prob < default_threshold

        x = to_tensor(clean_cropped).unsqueeze(0)
        heat = gradcam_plus_plus(model, x, k)
        colour = matplotlib.colormaps[cmap_name](heat)[..., :3]
        overlay_arr = ((1.0 - alpha) * (np.asarray(display_cropped) / 255.0) + alpha * colour).clip(0, 1)
        overlay_img = Image.fromarray((overlay_arr * 255).astype(np.uint8))

        st.divider()
        res_col, img_col = st.columns([1.1, 1.3], gap="large")

        with res_col:
            st.subheader("Diagnostic Inference")
            if is_uncertain:
                st.warning(
                    f"**Uncertain Prediction (Confidence: {top_prob:.1%})**\n\n"
                    f"Top class ({LABELS[CLASSES[k]]}) fell below the {default_threshold:.0%} reliability threshold."
                )
            else:
                st.success(f"**Predicted Pattern:** {LABELS[CLASSES[k]]}")
                st.caption(f"{DESCRIPTIONS[CLASSES[k]]} — Calibrated confidence: **{top_prob:.1%}**")

            st.markdown("#### Class Probability Breakdown")
            for name, p in sorted(zip(CLASSES, probs.tolist()), key=lambda item: item[1], reverse=True):
                st.progress(p, text=f"{LABELS[name]}: {p:.1%}")

            file_label = getattr(active_file, "name", "sample_scan.png")
            probs_dict = {name: p for name, p in zip(CLASSES, probs.tolist())}
            pdf_bytes = generate_pdf_report(
                file_label, LABELS[CLASSES[k]], top_prob, is_uncertain, use_tta, probs_dict, display_cropped, overlay_img
            )
            st.download_button(
                label="📄 Download Clinical Research Report (.pdf)",
                data=pdf_bytes,
                file_name=f"NeuroScan_Report_{Path(file_label).stem}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with img_col:
            st.subheader("Visual Interpretability (Grad-CAM++)")
            v1, v2 = st.columns(2)
            v1.image(display_cropped, caption="Windowed Input (300×300)", use_container_width=True)
            v2.image(
                overlay_img,
                caption=f"Grad-CAM++ Focus: '{LABELS[CLASSES[k]]}'",
                use_container_width=True,
            )
            st.caption(
                "Grad-CAM++ uses second-order gradients to highlight focal regions driving the top prediction. "
                "Adjust Contrast/Brightness in the sidebar to inspect subtle margins."
            )

# ==========================================
# TAB 2: MULTI-SLICE SERIES TRIAGE
# ==========================================
with tab_batch:
    st.subheader("Multi-Slice Study Triage")
    st.markdown(
        "Upload multiple 2D slices (or a `.zip` archive of slices) from an MRI sequence. "
        "NeuroScan AI screens every slice and ranks the **highest-risk tumour slices** for priority review."
    )
    batch_uploads = st.file_uploader(
        "Upload multiple slices (JPG, PNG, DCM) or a ZIP archive",
        type=["jpg", "jpeg", "png", "dcm", "zip"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if batch_uploads:
        items_to_scan = []
        for f in batch_uploads:
            if f.name.lower().endswith(".zip"):
                with zipfile.ZipFile(f) as zf:
                    for info in zf.infolist():
                        if not info.is_dir() and Path(info.filename).suffix.lower() in {".jpg", ".jpeg", ".png", ".dcm"}:
                            buf = io.BytesIO(zf.read(info.filename))
                            buf.name = Path(info.filename).name
                            items_to_scan.append(buf)
            else:
                items_to_scan.append(f)

        if not items_to_scan:
            st.warning("No valid image slices found in the uploaded files.")
        else:
            results = []
            progress_bar = st.progress(0, text="Screening slices...")
            for idx, item in enumerate(items_to_scan):
                try:
                    img = load_medical_image(item)
                    if not bypass_mri_check and not looks_like_mri(img):
                        continue
                    cropped = crop_brain(img)
                    probs = predict_with_tta(model, cropped, temperature=temperature, use_tta=use_tta)
                    p_list = probs.tolist()
                    notumor_idx = CLASSES.index("notumor")
                    tumour_risk = 1.0 - p_list[notumor_idx]
                    top_k = int(probs.argmax())
                    results.append(
                        {
                            "name": item.name,
                            "top_class": LABELS[CLASSES[top_k]],
                            "confidence": float(probs[top_k]),
                            "tumour_risk": tumour_risk,
                            "image": cropped,
                            "top_k": top_k,
                        }
                    )
                except Exception:
                    continue
                progress_bar.progress((idx + 1) / len(items_to_scan), text=f"Processed {idx + 1}/{len(items_to_scan)} slices")
            progress_bar.empty()

            if results:
                results.sort(key=lambda r: r["tumour_risk"], reverse=True)
                st.success(f"Screened **{len(results)}** valid MRI slices.")

                st.markdown("#### 🚨 Top Flagged Slices (Highest Tumour Probability)")
                top_n = results[: min(3, len(results))]
                cols = st.columns(len(top_n))
                for col, res in zip(cols, top_n):
                    x = to_tensor(res["image"]).unsqueeze(0)
                    heat = gradcam_plus_plus(model, x, res["top_k"])
                    colour = matplotlib.colormaps[cmap_name](heat)[..., :3]
                    overlay = ((1.0 - alpha) * (np.asarray(res["image"]) / 255.0) + alpha * colour).clip(0, 1)
                    col.image(overlay, use_container_width=True)
                    col.markdown(
                        f"**{res['name']}**\n\n"
                        f"- Prediction: **{res['top_class']}** ({res['confidence']:.1%})\n"
                        f"- Combined Tumour Score: **{res['tumour_risk']:.1%}**"
                    )

                st.markdown("#### Full Series Triage Table")
                table_rows = [
                    {
                        "Slice Filename": r["name"],
                        "Top Prediction": r["top_class"],
                        "Top Confidence": f"{r['confidence']:.1%}",
                        "Combined Tumour Risk": f"{r['tumour_risk']:.1%}",
                    }
                    for r in results
                ]
                st.dataframe(table_rows, use_container_width=True)

# ==========================================
# TAB 3: MODEL BENCHMARKS
# ==========================================
with tab_metrics:
    st.subheader("Held-Out Test Set Performance")
    if not metrics:
        st.info("No `metrics.json` found in the project directory.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall Accuracy", f"{metrics.get('test_accuracy', 0):.1%}")
        m2.metric("Accuracy (When Answered)", f"{metrics.get('accuracy_when_answered', 0):.1%}")
        m3.metric("Coverage (Answered %)", f"{metrics.get('answered_fraction', 0):.1%}")
        m4.metric("False Negative Rate (Tumour → None)", f"{metrics.get('tumours_called_no_tumour', 0):.2%}")

        st.markdown("#### Per-Class Sensitivity (Recall)")
        recall_data = {
            "Glioma": metrics.get("recall_glioma", 0),
            "Meningioma": metrics.get("recall_meningioma", 0),
            "No Tumour": metrics.get("recall_notumor", 0),
            "Pituitary": metrics.get("recall_pituitary", 0),
        }
        for label, val in recall_data.items():
            st.progress(val, text=f"{label} Recall: {val:.1%}")

# ==========================================
# TAB 4: ARCHITECTURE & LIMITS
# ==========================================
with tab_about:
    st.subheader("System Architecture & Known Failure Modes")
    st.markdown(
        """
        **1. Preprocessing & Inference Pipeline (`common.py`)**
        - Converts slices to luminance, trims excess black margins (`threshold > 15`), pads to a 1:1 square, and resizes to `300 × 300`.
        - **Test-Time Augmentation (TTA):** Evaluates both the original slice and its anatomical horizontal mirror, averaging calibrated softmax distributions.
        - **Grad-CAM++:** Uses second-order gradient weighting for sharper spatial localization on irregular lesions.

        **2. Model & Calibration**
        - **Architecture:** `EfficientNet-V2-S` fine-tuned across 4 classes (`glioma`, `meningioma`, `notumor`, `pituitary`).
        - **Temperature Scaling & Abstention:** Logits are scaled by $T$ prior to softmax; predictions below the reliability threshold are flagged as **Uncertain**.

        **3. Clinical & Dataset Limitations**
        - Trained on public benchmark MRI datasets; **not validated in prospective hospital trials**.
        - Slice-level splits may contain multiple 2D slices from the same patient across train/test sets.
        - Operates on 2D slices rather than full 3D volumetric sequences (T1, T1c, T2, FLAIR).
        """
    )