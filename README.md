---
title: Chest X-Ray Disease Classifier
emoji: 🩻
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

<div align="center">

# 🩻 ChestX-Ray Disease Classifier

[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-blue)](https://huggingface.co/spaces/cyash1204/xray-disease-classifier)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Gradio](https://img.shields.io/badge/Gradio-4.x-F97316?logo=gradio&logoColor=white)](https://gradio.app)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](#-docker)

**Classify chest X-ray images into 10 thoracic disease categories using a DenseNet121 backbone.**

[Live Demo](https://huggingface.co/spaces/cyash1204/xray-disease-classifier) · [Report Bug](https://github.com/cyash24f3/xray-disease-classifier/issues) · [Request Feature](https://github.com/cyash24f3/xray-disease-classifier/issues)

</div>

---

## 📋 Overview

A production-quality demo application that classifies chest X-ray images into **10 disease categories** using a DenseNet121 deep learning model with ImageNet-pretrained weights. Built as a portfolio project inspired by the [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) dataset competition approach.

### Disease Categories

| | | | | |
|---|---|---|---|---|
| Atelectasis | Cardiomegaly | Effusion | Infiltration | Mass |
| Nodule | Pneumonia | Pneumothorax | Consolidation | Edema |

### Key Features

- 🔬 **DenseNet121** backbone with custom 10-class classifier head
- 🎨 **Polished Gradio UI** — dark medical/clinical theme with custom CSS
- ⚡ **FastAPI REST API** — programmatic access alongside the web UI
- 🐳 **Docker-ready** — optimized multi-stage build, HF Spaces compatible
- 🏥 **Medical image preprocessing** — resize, center crop, ImageNet normalization

---

## 📸 Screenshots

> *Screenshots will be added after deployment.*

<!-- ![Demo UI](docs/screenshot.png) -->

---

## 🏗️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Frontend** | Gradio 4.x (Blocks API) |
| **Backend** | FastAPI 0.115 + Uvicorn |
| **Model** | PyTorch DenseNet121 (ImageNet weights) |
| **Image Processing** | Pillow, torchvision transforms |
| **Container** | Docker (multi-stage, python:3.11-slim) |
| **Deployment** | Hugging Face Spaces (Docker SDK) |

---

## 🚀 Quick Start

### Local Development

```bash
# Clone the repo
git clone https://github.com/cyash24f3/xray-disease-classifier.git
cd xray-disease-classifier

# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

# Install dependencies (CPU-only PyTorch recommended for local dev)
pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

# Run the app
python -m app.main
```

The app will be available at **http://localhost:7860**.

### 🐳 Docker

```bash
# Build
docker build -t xray-classifier .

# Run
docker run -p 7860:7860 xray-classifier
```

---

## 📡 API Reference

### Health Check

```http
GET /api/health
```

**Response:**
```json
{
  "status": "ok",
  "model": "DenseNet121"
}
```

### Predict

```http
POST /api/predict
Content-Type: multipart/form-data
```

| Parameter | Type   | Description          |
|-----------|--------|----------------------|
| `file`    | binary | Chest X-ray image    |

**Response:**
```json
{
  "predictions": [
    {"label": "Pneumonia", "confidence": 0.7234},
    {"label": "Infiltration", "confidence": 0.5612},
    ...
  ],
  "top_prediction": "Pneumonia"
}
```

**cURL Example:**
```bash
curl -X POST http://localhost:7860/api/predict \
  -F "file=@chest_xray.png"
```

**Python Example:**
```python
import requests

with open("chest_xray.png", "rb") as f:
    resp = requests.post(
        "http://localhost:7860/api/predict",
        files={"file": f},
    )
print(resp.json())
```

---

## ☁️ Deploy to Hugging Face Spaces

1. **Create a new Space** at [huggingface.co/new-space](https://huggingface.co/new-space)
   - Select **Docker** as the SDK
   - Set visibility to Public

2. **Push your code:**
   ```bash
   git remote add hf https://huggingface.co/spaces/cyash1204/xray-disease-classifier
   git push hf main
   ```

3. The Space will automatically build the Docker image and deploy.

> **Note:** The first build takes a few minutes to download the DenseNet121 weights (~30 MB).

---

## 📁 Project Structure

```
xray-disease-classifier/
├── app/
│   ├── __init__.py
│   ├── model.py          # DenseNet121 classifier + inference
│   └── main.py           # FastAPI + Gradio Blocks UI
├── examples/             # Sample X-ray images (add your own)
├── Dockerfile            # Multi-stage, optimized build
├── requirements.txt      # Pinned dependencies
├── .gitignore
└── README.md
```

---

## ⚠️ Disclaimer

This is a **portfolio demonstration project** using a pretrained ImageNet backbone. The model has **not** been fine-tuned on clinical X-ray data and should **never** be used for actual medical diagnosis or clinical decision-making.

---

## 👤 Author

**Yash Chavan**
- GitHub: [@cyash24f3](https://github.com/cyash24f3)
- HF Spaces: [cyash1204](https://huggingface.co/cyash1204)

---

<div align="center">

Made with ❤️ using PyTorch · FastAPI · Gradio

</div>
