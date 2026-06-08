"""
model/mammogram_inference.py
─────────────────────────────
Inference pipeline for the multi-view EfficientNet-B4 mammogram classifier.

Innovation 4 — Test-Time Augmentation (TTA)
─────────────────────────────────────────────
At inference time, each image is passed through the model 8 times with
different augmentations (flips and 90° rotations). The predicted
probabilities are averaged across all 8 runs.

Why TTA works:
  The model never sees perfectly symmetrical versions of the same image
  during training due to stochastic augmentation. At test time, presenting
  multiple augmented versions and averaging "fills in" these unseen views,
  effectively acting as a free ensemble of 8 models.

  Expected improvement: +0.5–2% AUC with zero training cost.

Usage
─────
  from model.mammogram_inference import MammogramInferencePipeline
  from PIL import Image

  pipeline = MammogramInferencePipeline("model/mammogram_weights.pth")

  # Standard prediction
  img    = Image.open("mammogram.png")
  result = pipeline.predict(img)

  # TTA prediction (slower but more accurate)
  result = pipeline.predict_tta(img, n_augments=8)

  # Multi-view prediction (CC + MLO)
  cc_img  = Image.open("cc.dcm")
  mlo_img = Image.open("mlo.dcm")
  result  = pipeline.predict_multiview(cc_img, mlo_img)

  print(result)
  # { prediction, confidence, logits, birads, modality }
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model.mammogram_model import MultiViewMammogramClassifier
from utils.mammogram_preprocessing import (
    build_mammogram_inference_transform,
    load_mammogram,
)

logger = logging.getLogger(__name__)

# ── TTA augmentation set ──────────────────────────────────────────────────────
# 8 geometric transforms covering all flip/rotation combinations.
# No colour jitter — we want consistent intensity across augmentations.
def _build_tta_transforms(size: int = 512) -> List[transforms.Compose]:
    """Return list of 8 TTA transforms (identity + 7 augmentations)."""
    base = [
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    return [
        transforms.Compose(base),                                           # 1 original
        transforms.Compose([transforms.RandomHorizontalFlip(p=1.0)] + base),  # 2 hflip
        transforms.Compose([transforms.RandomVerticalFlip(p=1.0)]   + base),  # 3 vflip
        transforms.Compose([transforms.RandomRotation((90, 90))]    + base),  # 4 rot90
        transforms.Compose([transforms.RandomRotation((180, 180))]  + base),  # 5 rot180
        transforms.Compose([transforms.RandomRotation((270, 270))]  + base),  # 6 rot270
        transforms.Compose([                                                    # 7 hflip+rot90
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.RandomRotation((90, 90)),
        ] + base),
        transforms.Compose([                                                    # 8 vflip+rot90
            transforms.RandomVerticalFlip(p=1.0),
            transforms.RandomRotation((90, 90)),
        ] + base),
    ]


class MammogramInferencePipeline:
    """
    Multi-view EfficientNet-B4 inference pipeline with TTA support.

    Parameters
    ----------
    weights_path : str | Path | None
        Path to trained weights (.pth).
    device : str | None
        "cuda", "mps", or "cpu". Auto-detected if None.
    confidence_threshold : float
        Minimum probability to classify as malignant. Default 0.5.
    use_tta : bool
        Enable Test-Time Augmentation by default. Default False
        (use predict_tta() explicitly for TTA).
    """

    BIRADS_MAP = [
        (0.95, "BI-RADS 5 — Highly suggestive of malignancy"),
        (0.85, "BI-RADS 4C — High suspicion"),
        (0.75, "BI-RADS 4B — Moderate suspicion"),
        (0.60, "BI-RADS 4A — Low suspicion"),
        (0.50, "BI-RADS 3 — Probably benign — short follow-up"),
        (0.00, "BI-RADS 2 — Benign finding"),
    ]

    def __init__(
        self,
        weights_path:         Optional[Union[str, Path]] = None,
        device:               Optional[str]              = None,
        confidence_threshold: float                      = 0.5,
    ) -> None:
        self.device    = self._resolve_device(device)
        self.threshold = confidence_threshold
        self.transform = build_mammogram_inference_transform()
        self.tta_transforms = _build_tta_transforms()

        # Build multi-view model
        self.model = MultiViewMammogramClassifier(
            pretrained = weights_path is None,
        ).to(self.device)

        if weights_path is not None:
            weights_path = Path(weights_path)
            if not weights_path.exists():
                logger.warning(
                    "Mammogram weights not found at '%s'. "
                    "Using ImageNet init — predictions not clinically valid.",
                    weights_path,
                )
            else:
                checkpoint = torch.load(
                    weights_path,
                    map_location = self.device,
                    weights_only = True,
                )
                state = checkpoint.get("state_dict", checkpoint)
                self.model.load_state_dict(state, strict=True)
                logger.info(
                    "Mammogram pipeline ready on %s (weights: %s)",
                    self.device, weights_path.name,
                )
        else:
            logger.info(
                "Mammogram pipeline ready on %s (ImageNet init)",
                self.device,
            )

        self.model.eval()

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, image: Image.Image) -> dict:
        """
        Standard single-image prediction (no TTA).

        The image is used for both CC and MLO inputs — the model
        makes the best prediction it can from a single view.
        """
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = self.model.forward_single(tensor)
        return self._build_result(out)

    def predict_tta(
        self,
        image:       Image.Image,
        n_augments:  int = 8,
    ) -> dict:
        """
        Innovation 4 — Test-Time Augmentation prediction.

        Runs the image through n_augments different augmentations,
        averages the softmax probabilities, and returns the ensemble result.

        Parameters
        ----------
        image      : PIL image
        n_augments : number of TTA augmentations (max 8). Default 8.

        Returns
        -------
        Same dict schema as predict(), with modality="mammogram_tta".
        """
        n_augments = min(n_augments, len(self.tta_transforms))
        all_probs  = []

        with torch.inference_mode():
            for tf in self.tta_transforms[:n_augments]:
                tensor = tf(image).unsqueeze(0).to(self.device)
                out    = self.model.forward_single(tensor)
                all_probs.append(out["probs"])

        # Average probabilities across all augmentations
        avg_probs  = torch.stack(all_probs).mean(0)
        mal_conf   = float(avg_probs[0, 1])
        prediction = "malignant" if mal_conf >= self.threshold else "benign"
        confidence = mal_conf if prediction == "malignant" else float(avg_probs[0, 0])

        # Reconstruct result dict
        fake_logits = torch.log(avg_probs + 1e-8)
        return {
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "logits":     fake_logits,
            "birads":     self._get_birads(prediction, mal_conf),
            "modality":   "mammogram_tta",
            "n_augments": n_augments,
        }

    def predict_multiview(
        self,
        cc_image:  Image.Image,
        mlo_image: Image.Image,
    ) -> dict:
        """
        Full multi-view prediction using CC and MLO views.

        Parameters
        ----------
        cc_image  : craniocaudal view PIL image
        mlo_image : mediolateral oblique view PIL image
        """
        cc_tensor  = self.transform(cc_image).unsqueeze(0).to(self.device)
        mlo_tensor = self.transform(mlo_image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            out = self.model(cc_tensor, mlo_tensor)

        result = self._build_result(out)
        result["modality"] = "mammogram_multiview"
        return result

    def predict_multiview_tta(
        self,
        cc_image:  Image.Image,
        mlo_image: Image.Image,
        n_augments: int = 8,
    ) -> dict:
        """Multi-view prediction with TTA — highest accuracy, slowest."""
        n_augments = min(n_augments, len(self.tta_transforms))
        all_probs  = []

        with torch.inference_mode():
            for tf in self.tta_transforms[:n_augments]:
                cc_t  = tf(cc_image).unsqueeze(0).to(self.device)
                mlo_t = tf(mlo_image).unsqueeze(0).to(self.device)
                out   = self.model(cc_t, mlo_t)
                all_probs.append(out["probs"])

        avg_probs  = torch.stack(all_probs).mean(0)
        mal_conf   = float(avg_probs[0, 1])
        prediction = "malignant" if mal_conf >= self.threshold else "benign"
        confidence = mal_conf if prediction == "malignant" else float(avg_probs[0, 0])
        fake_logits = torch.log(avg_probs + 1e-8)

        return {
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "logits":     fake_logits,
            "birads":     self._get_birads(prediction, mal_conf),
            "modality":   "mammogram_multiview_tta",
            "n_augments": n_augments,
        }

    def predict_dicom(self, path: Union[str, Path]) -> dict:
        """Load a DICOM file and run standard prediction."""
        image = load_mammogram(path)
        return self.predict(image)

    def predict_dicom_tta(self, path: Union[str, Path]) -> dict:
        """Load a DICOM file and run TTA prediction."""
        image = load_mammogram(path)
        return self.predict_tta(image)

    def _get_birads(self, prediction: str, mal_prob: float) -> str:
        if prediction == "benign":
            return ("BI-RADS 3 — Probably benign — short-interval follow-up"
                    if mal_prob >= 0.35 else "BI-RADS 2 — Benign finding")
        for threshold, label in self.BIRADS_MAP:
            if mal_prob >= threshold:
                return label
        return "BI-RADS 2 — Benign finding"

    def _build_result(self, out: dict) -> dict:
        probs      = out["probs"].squeeze()
        mal_conf   = float(probs[1])
        prediction = "malignant" if mal_conf >= self.threshold else "benign"
        confidence = mal_conf if prediction == "malignant" else float(probs[0])
        return {
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "logits":     out["logits"],
            "birads":     self._get_birads(prediction, mal_conf),
            "modality":   "mammogram",
        }

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
