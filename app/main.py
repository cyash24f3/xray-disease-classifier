"""
ChestX-Ray Disease Classifier — FastAPI + Gradio Application

Mounts a polished Gradio Blocks UI on a FastAPI backend that also
exposes a clean REST API for programmatic access.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List

import gradio as gr
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from app.model import DISEASE_LABELS, XRayClassifier, get_model

# ── Logging ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan (warm-up the model on startup) ──────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model into memory before the first request."""
    logger.info("🔬  Loading DenseNet121 backbone …")
    t0 = time.perf_counter()
    get_model()
    logger.info("✅  Model ready in %.1f s", time.perf_counter() - t0)
    yield
    logger.info("🛑  Shutting down")


# ── FastAPI ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="ChestX-Ray Disease Classifier",
    version="1.0.0",
    description="Classifies chest X-ray images into 10 thoracic disease categories.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST endpoints ───────────────────────────────────────────────────────
@app.get("/api/health", tags=["system"])
async def health_check() -> Dict[str, str]:
    """Liveness / readiness probe."""
    return {"status": "ok", "model": "DenseNet121"}


@app.post("/api/predict", tags=["inference"])
async def api_predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Accept an uploaded image and return disease predictions.

    Returns
    -------
    dict
        ``predictions``  – list of {label, confidence} sorted desc.
        ``top_prediction`` – the label with highest confidence.
    """
    image = Image.open(file.file)
    model = get_model()
    preds = model.predict(image)

    return {
        "predictions": [{"label": p.label, "confidence": p.confidence} for p in preds],
        "top_prediction": preds[0].label,
    }


# ── Gradio inference wrapper ─────────────────────────────────────────────
def gradio_predict(image: np.ndarray | None):
    """Called by Gradio — receives numpy HWC uint8 array."""
    if image is None:
        return "Upload an X-ray image to begin.", {}

    pil_image = Image.fromarray(image.astype("uint8"), "RGB")
    model = get_model()
    preds = model.predict(pil_image)

    top = preds[0]
    label_text = f"**{top.label}** — {top.confidence * 100:.1f}% confidence"
    confidences = {p.label: p.confidence for p in preds}

    return label_text, confidences


# ── Custom CSS ───────────────────────────────────────────────────────────
CUSTOM_CSS = """
/* ── Global ────────────────────────────────────────────────────── */
.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

/* ── Header ────────────────────────────────────────────────────── */
#header-title {
    text-align: center;
    font-size: 2.25rem;
    font-weight: 800;
    background: linear-gradient(135deg, #0ea5e9, #06b6d4, #14b8a6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.15rem;
    letter-spacing: -0.5px;
}
#header-sub {
    text-align: center;
    font-size: 0.95rem;
    opacity: 0.7;
    margin-bottom: 1.25rem;
}
#header-sub a { color: #38bdf8; text-decoration: none; }
#header-sub a:hover { text-decoration: underline; }

/* ── Cards ─────────────────────────────────────────────────────── */
.input-card, .output-card {
    border: 1px solid rgba(56, 189, 248, 0.2) !important;
    border-radius: 14px !important;
    background: rgba(15, 23, 42, 0.45) !important;
    padding: 1rem !important;
}

/* ── Predict button ────────────────────────────────────────────── */
#predict-btn {
    background: linear-gradient(135deg, #0ea5e9, #06b6d4) !important;
    color: #fff !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2.5rem !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
}
#predict-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(14, 165, 233, 0.35) !important;
}

/* ── Footer ────────────────────────────────────────────────────── */
#footer-text {
    text-align: center;
    font-size: 0.8rem;
    opacity: 0.5;
    margin-top: 1.5rem;
    padding-top: 1rem;
    border-top: 1px solid rgba(255,255,255,0.08);
}

/* ── Disease classes pills ─────────────────────────────────────── */
#disease-list {
    text-align: center;
    margin-bottom: 1rem;
}
#disease-list span {
    display: inline-block;
    background: rgba(14, 165, 233, 0.12);
    color: #7dd3fc;
    font-size: 0.75rem;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    margin: 0.2rem;
    border: 1px solid rgba(14, 165, 233, 0.2);
}

/* ── Top prediction markdown ───────────────────────────────────── */
#top-pred { font-size: 1.15rem; text-align: center; }
"""

# ── Disease pills HTML ──────────────────────────────────────────────────
_pills = "".join(f"<span>{d}</span>" for d in DISEASE_LABELS)
DISEASE_PILLS_HTML = f'<div id="disease-list">{_pills}</div>'


# ── Gradio Blocks UI ────────────────────────────────────────────────────
def build_gradio_app() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.cyan,
        secondary_hue=gr.themes.colors.sky,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
    ).set(
        body_background_fill="*neutral_950",
        body_background_fill_dark="*neutral_950",
        block_background_fill="*neutral_900",
        block_background_fill_dark="*neutral_900",
        button_primary_background_fill="*primary_600",
    )

    with gr.Blocks(
        theme=theme,
        css=CUSTOM_CSS,
        title="ChestX-Ray Disease Classifier",
        analytics_enabled=False,
    ) as demo:
        # ── Header ──
        gr.Markdown(
            "<h1 id='header-title'>🩻 ChestX-Ray Disease Classifier</h1>",
        )
        gr.Markdown(
            "<p id='header-sub'>A portfolio demo by <strong>Yash Chavan</strong> · "
            "<a href='https://github.com/cyash24f3/xray-disease-classifier' target='_blank'>"
            "GitHub ↗</a> · DenseNet121 backbone · 10 disease categories</p>",
        )
        gr.HTML(DISEASE_PILLS_HTML)

        # ── Main layout ──
        with gr.Row(equal_height=True):
            with gr.Column(scale=1, elem_classes="input-card"):
                gr.Markdown("### 📤 Upload X-Ray")
                image_input = gr.Image(
                    type="numpy",
                    label="Chest X-Ray Image",
                    sources=["upload", "clipboard"],
                    height=340,
                )
                predict_btn = gr.Button(
                    "🔍  Classify",
                    variant="primary",
                    elem_id="predict-btn",
                )

            with gr.Column(scale=1, elem_classes="output-card"):
                gr.Markdown("### 📊 Results")
                top_label = gr.Markdown(
                    value="*Awaiting image…*",
                    elem_id="top-pred",
                )
                confidence_chart = gr.Label(
                    label="Confidence Scores",
                    num_top_classes=10,
                )

        # ── Examples ──
        with gr.Accordion("📁 Example Images", open=False):
            gr.Markdown(
                "> *Example images will be added here.  "
                "Drop sample X-rays into the `examples/` folder and "
                "update the paths below.*"
            )
            gr.Examples(
                examples=[
                    # ["examples/sample_atelectasis.png"],
                    # ["examples/sample_cardiomegaly.png"],
                    # ["examples/sample_pneumonia.png"],
                ],
                inputs=[image_input],
                label="Click to load",
            )

        # ── Wire events ──
        predict_btn.click(
            fn=gradio_predict,
            inputs=[image_input],
            outputs=[top_label, confidence_chart],
        )
        image_input.change(
            fn=gradio_predict,
            inputs=[image_input],
            outputs=[top_label, confidence_chart],
        )

        # ── Footer ──
        gr.Markdown(
            "<p id='footer-text'>"
            "⚕️ <strong>Disclaimer</strong> — This is a <em>portfolio demonstration</em> "
            "using a pretrained ImageNet backbone.  It is <strong>not</strong> a medical "
            "diagnostic tool.  Do not use for clinical decision-making.<br>"
            "Built with FastAPI · Gradio · PyTorch &nbsp;|&nbsp; © 2026 Yash Chavan"
            "</p>"
        )

    return demo


# ── Mount Gradio on FastAPI ──────────────────────────────────────────────
gradio_app = build_gradio_app()
app = gr.mount_gradio_app(app, gradio_app, path="/")


# ── Entrypoint ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=7860,
        log_level="info",
    )
