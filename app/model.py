"""
ChestX-Ray Disease Classifier — Model Module

Uses a pretrained DenseNet121 backbone (ImageNet weights) with a custom
classifier head for 10 thoracic disease categories.  No saved weights are
needed; the backbone is downloaded once from torchvision on first startup.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

logger = logging.getLogger(__name__)

# ── Disease labels (order matches the original Kaggle notebook) ──────────
DISEASE_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
]

NUM_CLASSES: int = len(DISEASE_LABELS)

# ── Preprocessing pipeline (ImageNet stats, medical-image friendly) ──────
INFERENCE_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


@dataclass
class Prediction:
    """Single class prediction."""

    label: str
    confidence: float


class XRayClassifier:
    """Wraps a DenseNet121 model for chest X-ray disease classification.

    Parameters
    ----------
    device : str | None
        Force a specific device.  ``None`` → auto-detect (CUDA → CPU).
    """

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        logger.info("Initialising XRayClassifier on %s", self.device)

        # Load pretrained DenseNet121 backbone
        self.model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

        # Replace the classifier head for 10-class output
        in_features: int = self.model.classifier.in_features  # 1024
        self.model.classifier = nn.Linear(in_features, NUM_CLASSES)

        self.model.to(self.device)
        self.model.eval()
        logger.info("Model ready  (%d params)", sum(p.numel() for p in self.model.parameters()))

    # ── public API ───────────────────────────────────────────────────────
    @torch.inference_mode()
    def predict(self, image: Image.Image) -> List[Prediction]:
        """Run inference on a single PIL Image.

        Returns a list of ``Prediction`` objects sorted by descending
        confidence (sigmoid probabilities — multi-label style).
        """
        # Ensure RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        tensor = INFERENCE_TRANSFORMS(image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)  # (1, NUM_CLASSES)
        probabilities = torch.sigmoid(logits).squeeze(0).cpu().numpy()

        predictions = [
            Prediction(label=label, confidence=float(round(prob, 4)))
            for label, prob in zip(DISEASE_LABELS, probabilities)
        ]
        predictions.sort(key=lambda p: p.confidence, reverse=True)
        return predictions

    def predict_from_path(self, path: str) -> List[Prediction]:
        """Convenience wrapper that accepts a file path."""
        image = Image.open(path)
        return self.predict(image)


# ── Singleton ────────────────────────────────────────────────────────────
_model_instance: XRayClassifier | None = None


def get_model() -> XRayClassifier:
    """Return (and lazily create) the singleton classifier instance."""
    global _model_instance
    if _model_instance is None:
        _model_instance = XRayClassifier()
    return _model_instance
