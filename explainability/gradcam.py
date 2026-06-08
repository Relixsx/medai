"""
explainability/gradcam.py
─────────────────────────
Gradient-weighted Class Activation Mapping (Grad-CAM) for the
BreastCancerClassifier.

What it does
────────────
Grad-CAM answers the question:
  "Which regions of this histopathology image most influenced
   the model's prediction?"

It hooks into the last DenseNet feature layer (denseblock4 → norm5),
computes gradients of the predicted class score with respect to those
spatial feature maps, then produces a colour heatmap the same size as
the input image showing the most diagnostically relevant regions.

How it connects to the existing architecture
────────────────────────────────────────────
  model/model.py       → GradCAM wraps BreastCancerClassifier
                          Uses model.features (DenseNet backbone)
                          Uses model.classifier (head)
                          Uses model.pool (global avg pool)
                          Does NOT modify any of them

  model/inference.py   → GradCAM.explain() accepts the same image
                          formats as BreastCancerInferencePipeline.predict()
                          Returns logits compatible with inference output

  utils/preprocessing  → GradCAM uses ImagePreprocessor internally

Usage
─────
    import sys
    sys.path.insert(0, "/path/to/medical-ai")

    from model.model          import BreastCancerClassifier
    from explainability        import GradCAM

    model    = BreastCancerClassifier(pretrained=False)
    # model.load_state_dict(torch.load("model/weights.pth")["state_dict"])

    cam      = GradCAM(model)
    result   = cam.explain("slide.png")

    # result = {
    #   "prediction"  : "malignant",
    #   "confidence"  : 0.934,
    #   "logits"      : tensor([[-2.14, 3.87]]),
    #   "heatmap"     : np.ndarray  shape (224, 224)  values [0, 1]
    #   "overlay"     : PIL.Image   heatmap blended on original image
    #   "cam_raw"     : np.ndarray  unresized raw cam before upscale
    # }

    result["overlay"].save("gradcam_output.png")
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# Allow running from any working directory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.preprocessing import ImagePreprocessor

# Label map — must match model/inference.py
LABEL_MAP = {0: "benign", 1: "malignant"}

# Colour map for heatmap overlay (BGR → RGB matplotlib-style jet)
# Pre-computed jet colourmap: value in [0,1] → (R, G, B) in [0, 255]
def _jet_colormap(value: float) -> tuple[int, int, int]:
    """Map a scalar in [0,1] to an RGB colour using the jet colourmap."""
    v = float(np.clip(value, 0.0, 1.0))
    r = int(np.clip(1.5 - abs(4 * v - 3), 0, 1) * 255)
    g = int(np.clip(1.5 - abs(4 * v - 2), 0, 1) * 255)
    b = int(np.clip(1.5 - abs(4 * v - 1), 0, 1) * 255)
    return r, g, b


def _apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """
    Convert a (H, W) float array in [0, 1] to a (H, W, 3) uint8 RGB array
    using the jet colourmap. Avoids matplotlib dependency.
    """
    h, w = heatmap.shape
    rgb  = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            rgb[i, j] = _jet_colormap(heatmap[i, j])
    return rgb


class GradCAM:
    """
    Grad-CAM for BreastCancerClassifier.

    Hooks into the final DenseNet feature layer (norm5 — the batch norm
    after denseblock4) to capture spatial activations and their gradients.
    This layer produces (B, 1024, 7, 7) feature maps — the same tensor
    that model.get_feature_maps() returns, now with gradient tracking.

    Parameters
    ----------
    model : BreastCancerClassifier
        The model to explain. Must be the same BreastCancerClassifier
        from model/model.py — no modifications needed.
    device : str | None
        "cuda", "mps", or "cpu". Auto-detected if None.
    target_layer : str
        Name of the layer in model.features to hook.
        Default "norm5" = final BatchNorm after denseblock4.
        This is the deepest spatial layer before global pooling.
    alpha : float
        Blend weight for the overlay image. 0.0 = original only,
        1.0 = heatmap only. Default 0.5.
    """

    def __init__(
        self,
        model:        "BreastCancerClassifier",
        device:       Optional[str] = None,
        target_layer: str           = "norm5",
        alpha:        float         = 0.5,
    ) -> None:
        self.device       = self._resolve_device(device)
        self.alpha        = alpha
        self.preprocessor = ImagePreprocessor()

        # Set model to eval — Grad-CAM still needs gradients but not
        # dropout randomness. eval() disables dropout, keeps grad flow.
        self.model = model.eval().to(self.device)

        # ── Hook storage ──────────────────────────────────────────────────────
        # These are filled by the forward and backward hooks on each call.
        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None

        # ── Register hooks on the target layer ───────────────────────────────
        # target_layer is a named layer inside model.features (DenseNet backbone)
        # "norm5" is the final BatchNorm, output shape: (B, 1024, 7, 7)
        target = dict(model.features.named_modules())[target_layer]

        # Forward hook: fires after the layer's forward() — captures activations
        target.register_forward_hook(self._save_activations)

        # Backward hook: fires after gradients flow back — captures gradients
        target.register_full_backward_hook(self._save_gradients)

    # ── Hook callbacks ────────────────────────────────────────────────────────

    def _save_activations(self, module, input, output) -> None:
        """Called automatically after the target layer's forward pass."""
        # Detach from graph — we only need the values, not to backprop through
        # the stored activations themselves
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output) -> None:
        """Called automatically during backward pass through the target layer."""
        # grad_output[0] = gradients w.r.t. the layer's output tensor
        self._gradients = grad_output[0].detach()

    # ── Main API ──────────────────────────────────────────────────────────────

    def explain(
        self,
        image: Union[str, Path, "Image.Image", np.ndarray, torch.Tensor],
        class_idx: Optional[int] = None,
    ) -> dict:
        """
        Run Grad-CAM on a single histopathology image.

        Parameters
        ----------
        image : any format accepted by ImagePreprocessor
            The histopathology patch or slide to explain.
        class_idx : int | None
            Which class to generate the heatmap for.
            None (default) = use the predicted class (argmax).
            0 = benign,  1 = malignant.

        Returns
        -------
        dict
            {
                "prediction"  : str          — "benign" | "malignant"
                "confidence"  : float        — probability of predicted class
                "logits"      : Tensor[1,2]  — raw pre-softmax scores
                "heatmap"     : ndarray      — (224,224) float in [0,1]
                "overlay"     : PIL.Image    — heatmap blended onto image
                "cam_raw"     : ndarray      — (7,7) unresized raw CAM
            }
        """
        # ── Preprocess ────────────────────────────────────────────────────────
        tensor = self.preprocessor(image).to(self.device)   # (1, 3, 224, 224)

        # Keep original image for overlay (denormalize for display)
        original_pil = self._tensor_to_pil(tensor[0])

        # ── Forward pass WITH gradients ───────────────────────────────────────
        # We cannot use torch.inference_mode() here — Grad-CAM requires
        # gradients to flow backward through the network.
        # model.eval() is still set so dropout is off.
        tensor.requires_grad_(True)

        output = self.model(tensor)          # {"logits": (1,2), "probs": (1,2)}
        logits = output["logits"]            # (1, 2)
        probs  = output["probs"]             # (1, 2)

        # ── Determine target class ────────────────────────────────────────────
        if class_idx is None:
            class_idx = int(torch.argmax(probs, dim=1).item())

        confidence  = float(probs[0, class_idx].item())
        prediction  = LABEL_MAP[class_idx]

        # ── Backward pass — gradients of class score w.r.t. feature maps ─────
        self.model.zero_grad()

        # Score for the target class — scalar
        class_score = logits[0, class_idx]
        class_score.backward()               # fills self._gradients via hook

        # ── Compute Grad-CAM weights ──────────────────────────────────────────
        # gradients: (1, 1024, 7, 7) — how much each spatial location in each
        #            channel affected the class score
        # Global average pool the gradients → (1, 1024, 1, 1)
        # This gives the importance weight for each of the 1024 channels
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, 1024, 1, 1)

        # activations: (1, 1024, 7, 7) — what the layer actually responded to
        # Weighted sum across channels → (1, 1, 7, 7)
        # Each of 1024 channels is multiplied by its importance weight
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, 7, 7)

        # ── Post-process ──────────────────────────────────────────────────────
        # ReLU: keep only positive contributions — negative means the region
        # pushed AGAINST the predicted class, which we don't visualize
        cam = torch.relu(cam)

        # Convert to numpy, remove batch and channel dims → (7, 7)
        cam_raw = cam[0, 0].cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = cam_raw.min(), cam_raw.max()
        if cam_max > cam_min:
            cam_norm = (cam_raw - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_raw)

        # Upsample from 7×7 to 224×224 using PIL (no scipy dependency)
        heatmap = self._upsample_cam(cam_norm, size=(224, 224))

        # ── Build overlay ─────────────────────────────────────────────────────
        overlay = self._build_overlay(original_pil, heatmap)

        return {
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "logits":     logits.detach().cpu(),
            "heatmap":    heatmap,                # (224, 224) float [0, 1]
            "overlay":    overlay,                # PIL.Image
            "cam_raw":    cam_raw,                # (7, 7)   raw before upsample
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _upsample_cam(self, cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """
        Upsample a (7, 7) CAM to the target size using PIL bilinear resize.
        Returns a float32 ndarray normalized to [0, 1].
        """
        cam_uint8 = (cam * 255).astype(np.uint8)
        cam_pil   = Image.fromarray(cam_uint8, mode="L")
        cam_pil   = cam_pil.resize(size, Image.BILINEAR)
        return np.array(cam_pil, dtype=np.float32) / 255.0

    def _build_overlay(
        self,
        original: "Image.Image",
        heatmap:  np.ndarray,
    ) -> "Image.Image":
        """
        Blend the jet-coloured heatmap onto the original image.

        Parameters
        ----------
        original : PIL.Image  — original image at 224×224
        heatmap  : ndarray    — (224, 224) float in [0, 1]

        Returns
        -------
        PIL.Image  — RGBA blended result
        """
        # Colour the heatmap using jet colourmap
        jet_rgb = _apply_jet_colormap(heatmap)    # (224, 224, 3) uint8
        jet_pil = Image.fromarray(jet_rgb, mode="RGB")

        # Ensure original is RGB
        original_rgb = original.convert("RGB")

        # Blend: overlay = (1 - alpha) * original + alpha * heatmap
        overlay = Image.blend(original_rgb, jet_pil, alpha=self.alpha)
        return overlay

    @staticmethod
    def _tensor_to_pil(tensor: torch.Tensor) -> "Image.Image":
        """
        Convert a (3, H, W) normalized tensor back to a PIL Image for display.
        Reverses ImageNet normalization so the image looks natural.
        """
        # ImageNet mean / std — same constants as preprocessing.py
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        # Denormalize: x_original = x_normalized * std + mean
        img = tensor.detach().cpu() * std + mean
        img = img.clamp(0, 1)

        # Convert to uint8 PIL Image
        arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
