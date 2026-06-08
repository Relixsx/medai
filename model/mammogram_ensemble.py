"""
model/mammogram_ensemble.py
────────────────────────────
Ensemble inference for the 3 EfficientNet-B4 mammogram models trained
on vast.ai (seeds 42, 123, 999).

IMPORTANT — architecture match
───────────────────────────────
These weights were trained with the SIMPLE single-view architecture
(feat / pool / head), NOT the multi-view fusion model. This file
defines the exact matching architecture so the checkpoints load with
strict=True. Do not use MultiViewMammogramClassifier with these weights.

Ensemble result (RSNA internal validation):
  Model seed=42:   AUC 0.7989
  Model seed=123:  AUC 0.8254
  Model seed=999:  AUC 0.8083
  ──────────────────────────────
  Ensemble image AUC:    0.8436
  Ensemble patient AUC:  0.8443   ← headline number
  Sensitivity: 70.1%   Specificity: 82.4%

Usage
─────
  from model.mammogram_ensemble import MammogramEnsemble
  from PIL import Image

  ens = MammogramEnsemble(
      weight_paths=[
          "model/model_s42.pth",
          "model/model_s123.pth",
          "model/model_s999.pth",
      ],
  )

  img    = Image.open("mammogram.png")
  result = ens.predict(img)            # averaged across 3 models
  result = ens.predict_tta(img)        # + test-time augmentation

  print(result)
  # { prediction, confidence, per_model, birads, modality }
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Union

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torchvision.models import EfficientNet_B4_Weights

logger = logging.getLogger(__name__)

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
TRAIN_SIZE = 384   # the models were trained at 384×384


# ── Architecture (must exactly match the vast.ai training script) ──────────────
class _Model(nn.Module):
    """EfficientNet-B4 single-view classifier — matches trained checkpoints."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        w = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        bb = models.efficientnet_b4(weights=w)
        self.feat = bb.features
        self.pool = bb.avgpool
        self.head = nn.Sequential(
            nn.BatchNorm1d(1792), nn.Dropout(0.4),
            nn.Linear(1792, 512), nn.ReLU(),
            nn.BatchNorm1d(512), nn.Dropout(0.3),
            nn.Linear(512, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.flatten(self.pool(self.feat(x)), 1))


def _build_val_transform(size: int = TRAIN_SIZE):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def _build_tta_transforms(size: int = TRAIN_SIZE) -> List[transforms.Compose]:
    base = [transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)]
    return [
        transforms.Compose(base),
        transforms.Compose([transforms.RandomHorizontalFlip(p=1.0)] + base),
        transforms.Compose([transforms.RandomVerticalFlip(p=1.0)]   + base),
        transforms.Compose([transforms.RandomRotation((10, 10))]    + base),
    ]


class MammogramEnsemble:
    """
    Averaging ensemble of the 3 trained EfficientNet-B4 mammogram models.

    Parameters
    ----------
    weight_paths : list of paths to the 3 .pth checkpoints.
    device       : "cuda" | "mps" | "cpu". Auto-detected if None.
    threshold    : decision threshold for malignant. Default 0.5
                   (override with the ensemble threshold from results.json).
    """

    BIRADS_MAP = [
        (0.90, "BI-RADS 5 — Highly suggestive of malignancy"),
        (0.75, "BI-RADS 4C — High suspicion"),
        (0.55, "BI-RADS 4B — Moderate suspicion"),
        (0.40, "BI-RADS 4A — Low suspicion"),
    ]

    def __init__(
        self,
        weight_paths: List[Union[str, Path]],
        device:       Optional[str] = None,
        threshold:    float         = 0.5,
    ) -> None:
        self.device         = self._resolve_device(device)
        self.threshold      = threshold
        self.transform      = _build_val_transform()
        self.tta_transforms = _build_tta_transforms()
        self.models: List[_Model] = []
        self.member_aucs: List[float] = []

        for path in weight_paths:
            path = Path(path)
            if not path.exists():
                logger.warning("Ensemble member not found: %s — skipping", path)
                continue
            m = _Model(pretrained=False).to(self.device)
            ckpt  = torch.load(path, map_location=self.device, weights_only=False)
            state = ckpt.get("state_dict", ckpt)
            m.load_state_dict(state, strict=True)
            m.eval()
            self.models.append(m)
            auc = ckpt.get("metrics", {}).get("auc", 0.0)
            self.member_aucs.append(float(auc) if isinstance(auc, (int, float)) else 0.0)
            logger.info("Loaded %s (AUC=%s)", path.name, auc)

        if not self.models:
            raise RuntimeError("No ensemble members loaded — check weight paths.")

        # Best-performing member, used for single-model tasks like Grad-CAM
        # (saliency maps are inherently per-model; the strongest member is
        # the most representative choice).
        best_idx       = int(max(range(len(self.models)),
                                 key=lambda i: self.member_aucs[i]))
        self.cam_model = self.models[best_idx]

        logger.info("Ensemble ready: %d models on %s (CAM model: member %d)",
                    len(self.models), self.device, best_idx)

    # ── Public API ────────────────────────────────────────────────────────────
    def predict(self, image: Image.Image) -> dict:
        """Average P(cancer) across all models for a single image."""
        tensor    = self.transform(image).unsqueeze(0).to(self.device)
        per_model = []
        with torch.inference_mode():
            for m in self.models:
                p = torch.softmax(m(tensor), dim=1)[0, 1].item()
                per_model.append(round(p, 6))
        return self._build_result(per_model)

    def predict_tta(self, image: Image.Image) -> dict:
        """Average across all models AND all TTA augmentations."""
        per_model = []
        with torch.inference_mode():
            for m in self.models:
                probs = []
                for tf in self.tta_transforms:
                    t = tf(image).unsqueeze(0).to(self.device)
                    probs.append(torch.softmax(m(t), dim=1)[0, 1].item())
                per_model.append(round(sum(probs) / len(probs), 6))
        out = self._build_result(per_model)
        out["modality"] = "mammogram_ensemble_tta"
        return out

    # ── Helpers ─────────────────────────────────────────────────────────────
    def _build_result(self, per_model: List[float]) -> dict:
        mal_conf   = sum(per_model) / len(per_model)
        prediction = "malignant" if mal_conf >= self.threshold else "benign"
        confidence = mal_conf if prediction == "malignant" else (1 - mal_conf)
        return {
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "malignant_probability": round(mal_conf, 6),
            "per_model": per_model,
            "birads":    self._get_birads(prediction, mal_conf),
            "modality":  "mammogram_ensemble",
            "n_models":  len(per_model),
        }

    def _get_birads(self, prediction: str, mal_prob: float) -> str:
        if prediction == "benign":
            return ("BI-RADS 3 — Probably benign — short-interval follow-up"
                    if mal_prob >= 0.30 else "BI-RADS 2 — Benign finding")
        for thr, label in self.BIRADS_MAP:
            if mal_prob >= thr:
                return label
        return "BI-RADS 4A — Low suspicion"

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ens = MammogramEnsemble([
        "model/model_s42.pth",
        "model/model_s123.pth",
        "model/model_s999.pth",
    ])
    # Random tensor sanity check — confirms all 3 load and run
    dummy = Image.new("RGB", (512, 512), 128)
    print(ens.predict(dummy))
