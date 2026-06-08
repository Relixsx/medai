"""
explainability/mammogram_gradcam.py
────────────────────────────────────
Grad-CAM for the EfficientNet-B4 mammogram models.

Why a separate class from gradcam.py?
─────────────────────────────────────
The histopathology GradCAM in gradcam.py is hardwired for DenseNet-121:
  • it hooks model.features["norm5"]      — EfficientNet has no norm5
  • it expects model(x) → {"logits","probs"} dict
  • it preprocesses at 224×224            — mammograms train at 384×384

The mammogram ensemble members (model/mammogram_ensemble.py::_Model) are
EfficientNet-B4 with a .feat / .pool / .head structure and a bare-tensor
forward. This class targets that architecture directly.

It hooks the final EfficientNet feature block (model.feat), which outputs
(B, 1792, 12, 12) at 384×384 input, computes gradient-weighted activations
for the target class, and upsamples to a 384×384 heatmap + overlay.

Returns the same dict schema the API expects:
  prediction, confidence, logits (Tensor[1,2]), heatmap (384²), overlay (PIL), cam_raw
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

LABEL_MAP = {0: "benign", 1: "malignant"}
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
INPUT_SIZE = 384   # mammogram models were trained at 384×384


def _jet_colormap_vectorized(heatmap: np.ndarray) -> np.ndarray:
    """(H,W) float [0,1] → (H,W,3) uint8 RGB via jet colourmap. Vectorised."""
    v = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


class MammogramGradCAM:
    """
    Grad-CAM for a single EfficientNet-B4 mammogram model.

    Parameters
    ----------
    model : the _Model instance (or any module exposing `.feat`).
    device : "cuda" | "mps" | "cpu". Auto-detected if None.
    alpha : overlay blend weight. Default 0.5.
    """

    def __init__(
        self,
        model:  nn.Module,
        device: Optional[str] = None,
        alpha:  float         = 0.5,
    ) -> None:
        self.device = self._resolve_device(device)
        self.alpha  = alpha
        self.model  = model.eval().to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None

        # Hook the final EfficientNet feature block.
        # model.feat is the EfficientNet `features` Sequential; its output is
        # the deepest spatial feature map before global pooling.
        target = self._find_target_layer(model)
        target.register_forward_hook(self._save_activations)
        target.register_full_backward_hook(self._save_gradients)

    @staticmethod
    def _find_target_layer(model: nn.Module) -> nn.Module:
        """Locate the conv feature module to hook."""
        if hasattr(model, "feat"):
            return model.feat          # ensemble _Model
        if hasattr(model, "features"):
            return model.features      # torchvision-style EfficientNet
        raise AttributeError(
            "Model has neither `.feat` nor `.features` — cannot attach Grad-CAM."
        )

    # ── Hook callbacks ──────────────────────────────────────────────────────
    def _save_activations(self, module, inp, out) -> None:
        self._activations = out.detach()

    def _save_gradients(self, module, grad_in, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    # ── Main API ────────────────────────────────────────────────────────────
    def explain(
        self,
        image:     Union[Image.Image, str],
        class_idx: Optional[int] = None,
    ) -> dict:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        else:
            image = image.convert("RGB")

        tensor = self.transform(image).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)

        # Forward — _Model returns a bare (1,2) logits tensor
        logits = self.model(tensor)
        if isinstance(logits, dict):           # tolerate dict-returning models
            logits = logits["logits"]
        probs = torch.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, class_idx].item())
        prediction = LABEL_MAP[class_idx]

        # Backward — gradients of the class score w.r.t. feature maps
        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Grad-CAM: channel weights = mean gradient over spatial dims
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)        # (1,C,1,1)
        cam     = (weights * self._activations).sum(dim=1, keepdim=True)# (1,1,h,w)
        cam     = torch.relu(cam)

        cam_raw = cam[0, 0].cpu().numpy()
        mn, mx  = cam_raw.min(), cam_raw.max()
        cam_norm = (cam_raw - mn) / (mx - mn) if mx > mn else np.zeros_like(cam_raw)

        heatmap = self._upsample(cam_norm, (INPUT_SIZE, INPUT_SIZE))
        overlay = self._build_overlay(image.resize((INPUT_SIZE, INPUT_SIZE)), heatmap)

        return {
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "logits":     logits.detach().cpu(),
            "heatmap":    heatmap,
            "overlay":    overlay,
            "cam_raw":    cam_raw,
        }

    # ── Helpers ─────────────────────────────────────────────────────────────
    @staticmethod
    def _upsample(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        t  = torch.from_numpy(cam).float()[None, None]
        up = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        return up[0, 0].numpy()

    def _build_overlay(self, original: Image.Image, heatmap: np.ndarray) -> Image.Image:
        jet = Image.fromarray(_jet_colormap_vectorized(heatmap), mode="RGB")
        return Image.blend(original.convert("RGB"), jet, alpha=self.alpha)

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
