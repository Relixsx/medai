"""
model/mammogram_model.py
─────────────────────────
EfficientNet-B4 mammogram classifier with five training innovations:

1. Multi-View Patient Fusion
   ── Siamese EfficientNet-B4 processes CC and MLO views with shared weights.
   ── ViewAttentionFusion layer learns which view to trust more per case.
   ── Patient-level prediction combines both breast views.
   ── Clinical motivation: radiologists always read CC+MLO together.

2. Focal Loss
   ── Addresses severe class imbalance (1.5% cancer rate in RSNA).
   ── FL(pt) = -α(1-pt)^γ · log(pt) — focuses on hard examples.
   ── Prevents the model from collapsing to "predict everything benign".

3. Mixed Precision Training (AMP)
   ── torch.cuda.amp.autocast — 2× faster, 40% less VRAM.
   ── Enables larger batch sizes on A10G.
   ── Used in training loop in modal_mammogram.py.

4. Test-Time Augmentation (TTA)
   ── Implemented in mammogram_inference.py.
   ── 8 augmented predictions averaged at inference.

5. Progressive Resizing
   ── Implemented in modal_mammogram.py.
   ── 256→384→512 curriculum during Phase 2 training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import EfficientNet_B4_Weights


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  INNOVATION 1 — VIEW ATTENTION FUSION                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class ViewAttentionFusion(nn.Module):
    """
    Soft-attention fusion of CC and MLO mammogram view features.

    Rather than naively averaging CC and MLO predictions, this module
    learns a per-sample attention weight — how much to trust each view.

    In benign cases the CC view often dominates.
    In malignant cases the view with the visible lesion drives the prediction.
    The attention mechanism learns this distinction from data.

    Architecture
    ────────────
      Input:  cc_feat  (B, D)  — EfficientNet features from CC view
              mlo_feat (B, D)  — EfficientNet features from MLO view

      Gate:   [cc_feat | mlo_feat] → Linear(2D, 2) → Softmax → (α_cc, α_mlo)

      Fusion: fused = α_cc · cc_feat + α_mlo · mlo_feat

      Residual gating adds a skip connection so the fusion can fall back
      to simple averaging if attention provides no benefit.

    Parameters
    ----------
    dim : int
        Feature dimension (1792 for EfficientNet-B4).
    dropout : float
        Dropout on the gate network. Default 0.2.
    """

    def __init__(self, dim: int = 1792, dropout: float = 0.2) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 2),
        )
        # Learnable residual blend — starts at 0.5/0.5
        self.residual_w = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        cc_feat:  torch.Tensor,   # (B, D)
        mlo_feat: torch.Tensor,   # (B, D)
    ) -> torch.Tensor:            # (B, D)
        concat  = torch.cat([cc_feat, mlo_feat], dim=-1)     # (B, 2D)
        weights = torch.softmax(self.gate(concat), dim=-1)   # (B, 2)
        α_cc    = weights[:, 0:1]   # (B, 1)
        α_mlo   = weights[:, 1:2]   # (B, 1)

        # Attention-weighted fusion + residual simple-average
        attended = α_cc * cc_feat + α_mlo * mlo_feat
        simple   = 0.5 * cc_feat + 0.5 * mlo_feat
        w        = torch.sigmoid(self.residual_w)
        return w * attended + (1 - w) * simple


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  INNOVATION 2 — FOCAL LOSS                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class FocalLoss(nn.Module):
    """
    Focal Loss for extreme class imbalance (Lin et al., 2017).

    RSNA 2022 has ~1.5% cancer rate. Standard cross-entropy loss with
    pos_weight is a blunt instrument — it upweights all positive samples
    equally. Focal Loss instead downweights easy negative examples,
    forcing the model to focus on hard-to-classify borderline cases.

    FL(pt) = -α · (1 - pt)^γ · log(pt)

    Parameters
    ----------
    alpha : float
        Balance parameter. 0.25 focuses on positives. Default 0.25.
    gamma : float
        Focusing parameter. 0 = standard CE, 2 = standard focal. Default 2.
    pos_weight : torch.Tensor | None
        Class weight for the positive (cancer) class. Multiplies alpha.
    label_smoothing : float
        Prevents overconfident predictions. Default 0.1.
    """

    def __init__(
        self,
        alpha:           float               = 0.25,
        gamma:           float               = 2.0,
        pos_weight:      torch.Tensor | None = None,
        label_smoothing: float               = 0.1,
    ) -> None:
        super().__init__()
        self.alpha           = alpha
        self.gamma           = gamma
        self.pos_weight      = pos_weight
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits:  torch.Tensor,   # (B, C)
        targets: torch.Tensor,   # (B,) long
    ) -> torch.Tensor:
        # Standard CE with label smoothing and class weights
        ce = F.cross_entropy(
            logits, targets,
            weight          = self.pos_weight,
            label_smoothing = self.label_smoothing,
            reduction       = "none",
        )
        # Focal modulation — downweight easy examples
        pt          = torch.exp(-ce)
        focal_loss  = self.alpha * (1 - pt) ** self.gamma * ce
        return focal_loss.mean()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  MULTI-VIEW MAMMOGRAM CLASSIFIER                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class MultiViewMammogramClassifier(nn.Module):
    """
    Siamese EfficientNet-B4 with attention-based CC+MLO view fusion.

    Both views are processed by the same EfficientNet-B4 backbone
    (weight sharing). The ViewAttentionFusion layer then combines
    the two feature vectors with a learned attention gate.

    Parameters
    ----------
    pretrained : bool
        Load ImageNet weights. Default True.
    freeze_backbone : bool
        Freeze backbone during Phase 1 training. Default False.
    dropout_rate : float
        Dropout in the classifier head. Default 0.4.
    """

    FEATURE_DIM = 1792   # EfficientNet-B4 output channels

    def __init__(
        self,
        pretrained:      bool  = True,
        freeze_backbone: bool  = False,
        dropout_rate:    float = 0.4,
    ) -> None:
        super().__init__()

        # Shared backbone — same weights for both views (Siamese)
        weights          = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone         = models.efficientnet_b4(weights=weights)
        self.features    = backbone.features
        self.avgpool     = backbone.avgpool

        # Freeze for Phase 1
        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False

        # View attention fusion
        self.fusion = ViewAttentionFusion(dim=self.FEATURE_DIM)

        # Classifier head
        D = self.FEATURE_DIM
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(D),
            nn.Dropout(p=dropout_rate),
            nn.Linear(D, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(512, 2),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a single view to a feature vector (B, D)."""
        feat   = self.features(x)                # (B, D, H, W)
        pooled = self.avgpool(feat)              # (B, D, 1, 1)
        return torch.flatten(pooled, 1)          # (B, D)

    def forward(
        self,
        cc_view:  torch.Tensor,   # (B, 3, H, W) — craniocaudal view
        mlo_view: torch.Tensor,   # (B, 3, H, W) — mediolateral oblique view
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass with both views.

        Returns dict with "logits" (B,2) and "probs" (B,2).
        """
        cc_feat  = self.encode(cc_view)          # (B, D)
        mlo_feat = self.encode(mlo_view)         # (B, D)
        fused    = self.fusion(cc_feat, mlo_feat)# (B, D)
        logits   = self.classifier(fused)        # (B, 2)
        probs    = torch.softmax(logits, dim=1)
        return {"logits": logits, "probs": probs}

    def forward_single(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Single-view forward pass — duplicates input for both CC and MLO.
        Used at inference when only one image is available.
        """
        return self.forward(x, x)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SINGLE-VIEW CLASSIFIER (kept for backward compatibility)                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class MammogramClassifier(nn.Module):
    """
    Single-view EfficientNet-B4 (original architecture).
    Kept for backward compatibility with existing inference code.
    """

    def __init__(
        self,
        pretrained:      bool  = True,
        freeze_backbone: bool  = False,
        dropout_rate:    float = 0.4,
        num_classes:     int   = 2,
    ) -> None:
        super().__init__()
        weights       = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone      = models.efficientnet_b4(weights=weights)
        self.features = backbone.features
        self.avgpool  = backbone.avgpool

        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False

        D = 1792
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(D),
            nn.Dropout(p=dropout_rate),
            nn.Linear(D, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat   = self.features(x)
        pooled = self.avgpool(feat)
        flat   = torch.flatten(pooled, 1)
        logits = self.classifier(flat)
        return {"logits": logits, "probs": torch.softmax(logits, dim=1)}
