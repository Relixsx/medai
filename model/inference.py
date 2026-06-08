"""
model/inference.py
──────────────────
End-to-end inference pipeline.

Usage
─────
    from model import BreastCancerInferencePipeline

    pipeline = BreastCancerInferencePipeline(weights_path="model/weights.pth")
    result   = pipeline.predict("slide_001.png")

    # result → {
    #   "prediction" : "malignant",
    #   "confidence" : 0.9341,
    #   "logits"     : tensor([[-2.14, 3.87]])
    # }

Output contract (per spec)
──────────────────────────
    {
        "prediction" : str           — "benign" | "malignant"
        "confidence" : float         — probability of the predicted class [0, 1]
        "logits"     : torch.Tensor  — raw model outputs (1, 2), pre-softmax
    }
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image

from .model import BreastCancerClassifier
from utils.preprocessing import ImagePreprocessor   # utils/ is a sibling package

logger = logging.getLogger(__name__)

# Class index → label mapping
LABEL_MAP: dict[int, str] = {0: "benign", 1: "malignant"}


class BreastCancerInferencePipeline:
    """
    Self-contained inference pipeline for breast cancer classification.

    Parameters
    ----------
    weights_path : str | Path | None
        Path to a saved state_dict (.pt / .pth). Conventionally stored at
        model/weights.pth. If None, runs with ImageNet-pretrained backbone
        weights only (useful for integration testing before fine-tuning).
    device : str | None
        "cuda", "mps", or "cpu". Auto-detected when None.
    confidence_threshold : float
        Minimum confidence to return the predicted label; below this,
        the output still returns the argmax class but logs a low-confidence
        warning. Default: 0.5.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        confidence_threshold: float = 0.5,
    ) -> None:
        self.device = self._resolve_device(device)
        self.confidence_threshold = confidence_threshold
        self.preprocessor = ImagePreprocessor()

        # ── Build and load model ─────────────────────────────────────────────
        self.model = BreastCancerClassifier(pretrained=(weights_path is None))
        if weights_path is not None:
            self._load_weights(weights_path)

        self.model.eval()
        self.model.to(self.device)
        logger.info("Pipeline ready on device: %s", self.device)

    # ────────────────────────────────────────────────────────────────────────
    def predict(
        self,
        image: Union[str, Path, "Image.Image", np.ndarray, torch.Tensor],
    ) -> dict:
        """
        Run end-to-end inference on a single histopathology image.

        Parameters
        ----------
        image : str | Path | PIL.Image | np.ndarray | torch.Tensor
            Raw image in any supported format (see utils/preprocessing.py).

        Returns
        -------
        dict
            {
                "prediction" : str          — "benign" or "malignant"
                "confidence" : float        — predicted-class probability [0, 1]
                "logits"     : Tensor[1,2]  — raw pre-softmax scores
            }
        """
        tensor = self._preprocess(image)

        with torch.inference_mode():
            output = self.model(tensor)

        return self._format_output(output["logits"], output["probs"])

    # ────────────────────────────────────────────────────────────────────────
    def predict_batch(self, images: list) -> list[dict]:
        """
        Run inference on a batch of images.

        Parameters
        ----------
        images : list of any supported image type

        Returns
        -------
        list of prediction dicts (same schema as predict())
        """
        tensors = torch.cat([self._preprocess(img) for img in images], dim=0)
        tensors = tensors.to(self.device)

        with torch.inference_mode():
            output = self.model(tensors)

        results = []
        for i in range(tensors.size(0)):
            logit_i = output["logits"][i].unsqueeze(0)   # (1, 2)
            prob_i  = output["probs"][i].unsqueeze(0)    # (1, 2)
            results.append(self._format_output(logit_i, prob_i))
        return results

    # ── Internal helpers ─────────────────────────────────────────────────────
    def _preprocess(self, image) -> torch.Tensor:
        """Preprocess to (1, 3, 224, 224) on the correct device."""
        tensor = self.preprocessor(image)   # (1, 3, 224, 224) CPU
        return tensor.to(self.device)

    def _format_output(
        self,
        logits: torch.Tensor,
        probs: torch.Tensor,
    ) -> dict:
        """
        Convert raw model tensors into the specced output dictionary.

        Output contract
        ───────────────
            "prediction" : str   — "benign" | "malignant"
            "confidence" : float — probability of the predicted class
            "logits"     : Tensor[1, 2]
        """
        predicted_idx = int(torch.argmax(probs, dim=1).item())
        confidence    = float(probs[0, predicted_idx].item())
        prediction    = LABEL_MAP[predicted_idx]

        if confidence < self.confidence_threshold:
            logger.warning(
                "Low-confidence prediction: %s (%.3f). "
                "Treat result with caution.",
                prediction, confidence,
            )

        return {
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "logits":     logits.detach().cpu(),    # (1, 2), kept for Grad-CAM
        }

    def _load_weights(self, path: Union[str, Path]) -> None:
        """Load fine-tuned weights from a state_dict checkpoint."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Weights file not found: {path}")

        checkpoint = torch.load(path, map_location=self.device)

        # Support both raw state_dict and {'state_dict': ...} wrappers
        state_dict = checkpoint.get("state_dict", checkpoint)
        self.model.load_state_dict(state_dict, strict=True)
        logger.info("Loaded weights from: %s", path)

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
