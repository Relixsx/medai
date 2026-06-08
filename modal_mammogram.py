"""
modal_mammogram.py
───────────────────
Research-grade EfficientNet-B4 mammogram training — five innovations:

  1. Multi-View Patient Fusion   — Siamese EfficientNet + ViewAttentionFusion
  2. Focal Loss                  — α=0.25, γ=2, handles 1.5% cancer rate
  3. Mixed Precision (AMP)       — 2× faster, GradScaler
  4. Test-Time Augmentation      — in mammogram_inference.py
  5. Progressive Resizing        — 256→384→512 curriculum

Datasets:
  Training:         RSNA 2022 (USA, Kaggle)         54,706 images
  External val:     VinDr-Mammo (Vietnam, Kaggle)   20,000 images

Run:
  modal run modal_mammogram.py                  # full training
  modal run modal_mammogram.py --debug          # 5%, 2 epochs
  modal run modal_mammogram.py --skip-phase1    # resume phase 2
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from pathlib import Path

import modal

# ── Modal app ──────────────────────────────────────────────────────────────────
app = modal.App("medai-mammogram-research")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.2.0", "torchvision==0.17.0",
        "numpy<2.0", "pillow",
        "pydicom", "pylibjpeg", "python-gdcm",
        "kaggle", "pandas", "scikit-learn",
        "scipy", "tqdm", "matplotlib",
    )
    .apt_install("libgomp1", "unzip", "wget")

)

rsna_vol   = modal.Volume.from_name("rsna-mammogram-cache",  create_if_missing=True)
vindr_vol  = modal.Volume.from_name("vindr-mammo-cache",     create_if_missing=True)
out_vol    = modal.Volume.from_name("mammogram-outputs",     create_if_missing=True)

DATA_RSNA  = "/data/rsna"
DATA_VINDR = "/data/vindr"
OUT_DIR    = "/outputs"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── DICOM loader ───────────────────────────────────────────────────────────────
def _dicom_to_rgb(path: str):
    import numpy as np, pydicom
    from PIL import Image
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    dcm = pydicom.dcmread(path)
    try:
        arr = apply_voi_lut(dcm.pixel_array, dcm)
    except Exception:
        arr = dcm.pixel_array.astype(np.float32)
    arr = arr.astype(np.float32)
    mn, mx = arr.min(), arr.max()
    if mx > mn:
        arr = (arr - mn) / (mx - mn) * 255.0
    arr = arr.astype(np.uint8)
    if getattr(dcm, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = 255 - arr
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(arr, mode="RGB")


# ── Metrics ────────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_prob, threshold=0.5):
    import numpy as np
    from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.0
    cm  = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    return {
        "auc":         round(float(auc), 4),
        "sensitivity": round(tp / max(tp + fn, 1), 4),
        "specificity": round(tn / max(tn + fp, 1), 4),
        "ppv":         round(tp / max(tp + fp, 1), 4),
        "npv":         round(tn / max(tn + fn, 1), 4),
        "accuracy":    round((tp + tn) / max(len(y_true), 1), 4),
        "f1":          round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "n_pos":       int(y_true.sum()),
        "n_neg":       int((1 - y_true).sum()),
    }


def youden_threshold(y_true, y_prob):
    import numpy as np
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thr[np.argmax(j)])


def bootstrap_auc_ci(y_true, y_prob, n=1000):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(42)
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, yp = y_true[idx], y_prob[idx]
        if len(set(yt)) > 1:
            aucs.append(roc_auc_score(yt, yp))
    return round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)


# ── Training function ──────────────────────────────────────────────────────────
@app.function(
    image=image, gpu="a10g", timeout=86400,
    volumes={DATA_RSNA: rsna_vol, DATA_VINDR: vindr_vol, OUT_DIR: out_vol},
    secrets=[modal.Secret.from_name("kaggle"), modal.Secret.from_name("physionet")],

)
def train(
    phase1_epochs: int   = 5,
    phase2_epochs: int   = 15,
    batch_size:    int   = 8,
    phase1_lr:     float = 3e-4,
    phase2_lr:     float = 5e-5,
    max_lr:        float = 1e-3,
    focal_alpha:   float = 0.25,
    focal_gamma:   float = 2.0,
    skip_phase1:   bool  = False,
    debug:         bool  = False,
    seed:          int   = 42,
    num_workers:   int   = 4,
) -> dict:

    import random, sys
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from PIL import Image
    from sklearn.model_selection import train_test_split
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import OneCycleLR
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        logger.info("GPU : %s", torch.cuda.get_device_name(0))
        logger.info("VRAM: %.1f GB",
                    torch.cuda.get_device_properties(0).total_memory / 1e9)

    logger.info("=" * 70)
    logger.info("  EfficientNet-B4 Mammogram Training — 5 Innovations")
    logger.info("  1. Multi-view patient fusion  (Siamese + Attention)")
    logger.info("  2. Focal Loss                 (α=%.2f, γ=%.1f)",
                focal_alpha, focal_gamma)
    logger.info("  3. Mixed Precision AMP        (GradScaler)")
    logger.info("  4. TTA                        (inference — mammogram_inference.py)")
    logger.info("  5. Progressive Resizing       (256→384→512)")
    logger.info("  Train:    RSNA 2022 (USA)")
    logger.info("  Ext val:  VinDr-Mammo (Vietnam)")
    logger.info("=" * 70)

    # ── Download datasets ──────────────────────────────────────────────────────
    import subprocess

    rsna_dir  = Path(DATA_RSNA)
    vindr_dir = Path(DATA_VINDR)

    if not (rsna_dir / "train.csv").exists():
        logger.info("Downloading RSNA 2022 (~300 GB)...")
        os.makedirs(str(rsna_dir), exist_ok=True)

        # Delete any partial zip on the volume from previous failed run
        for old_zip in [rsna_dir / "rsna-breast-cancer-detection.zip"]:
            if old_zip.exists():
                logger.info("Removing partial zip from previous run...")
                os.remove(str(old_zip))

        # Download zip to /tmp (ephemeral container storage, not the volume)
        # Volume only stores unzipped files (~300GB), not zip+unzipped (~570GB)
        logger.info("Downloading zip to /tmp...")
        subprocess.run([
            "kaggle", "competitions", "download",
            "-c", "rsna-breast-cancer-detection",
            "-p", "/tmp",
        ], check=True)

        import glob as _glob
        zips = _glob.glob("/tmp/*.zip")
        tmp_zip = zips[0] if zips else "/tmp/rsna-breast-cancer-detection.zip"

        logger.info("Unzipping to volume (%s)...", rsna_dir)
        subprocess.run(["unzip", "-q", tmp_zip, "-d", str(rsna_dir)], check=True)

        os.remove(tmp_zip)
        logger.info("Done — zip removed from /tmp.")
        rsna_vol.commit()

    if not (vindr_dir / "breast-level_annotations.csv").exists():
        logger.info("Downloading VinDr-Mammo from PhysioNet (~70 GB)...")
        os.makedirs(str(vindr_dir), exist_ok=True)
        pn_user = os.environ.get("PHYSIONET_USERNAME", "")
        pn_pass = os.environ.get("PHYSIONET_PASSWORD", "")
        # Download only CSV annotations first (fast, ~1MB)
        for csv_file in ["breast-level_annotations.csv", "finding_annotations.csv"]:
            subprocess.run([
                "wget", "-N", "-c", "-q",
                f"--user={pn_user}",
                f"--password={pn_pass}",
                "-P", str(vindr_dir),
                f"https://physionet.org/files/vindr-mammo/1.0.0/{csv_file}",
            ], check=True)

        # Download DICOM images recursively — skip HTML pages
        subprocess.run([
            "wget", "-r", "-N", "-c", "-np", "-q",
            "--accept=*.dicom,*.dcm",
            "--reject=*.html,*.php,index*,robots*",
            f"--user={pn_user}",
            f"--password={pn_pass}",
            "-P", str(vindr_dir),
            "https://physionet.org/files/vindr-mammo/1.0.0/images/",
        ], check=True)
        import shutil
        nested = vindr_dir / "physionet.org" / "files" / "vindr-mammo" / "1.0.0"
        if nested.exists():
            for item in nested.iterdir():
                shutil.move(str(item), str(vindr_dir / item.name))
            shutil.rmtree(str(vindr_dir / "physionet.org"))
        vindr_vol.commit()
        logger.info("VinDr-Mammo downloaded from PhysioNet.")

    # ── Load and prepare RSNA labels ───────────────────────────────────────────
    rsna_df = pd.read_csv(rsna_dir / "train.csv")
    logger.info("RSNA — %d images | cancer rate: %.1f%%",
                len(rsna_df), 100 * rsna_df["cancer"].mean())

    if debug:
        rsna_df = rsna_df.sample(frac=0.05, random_state=seed).reset_index(drop=True)
        phase1_epochs = min(2, phase1_epochs)
        phase2_epochs = min(2, phase2_epochs)
        logger.info("DEBUG: %d RSNA samples", len(rsna_df))

    # ── Innovation 1: Build multi-view pairs ───────────────────────────────────
    # Group by patient + laterality to get CC+MLO pairs
    # Each case = one breast = (CC image, MLO image, cancer label)
    logger.info("Building multi-view pairs (patient × laterality)...")
    cases = []
    view_col = "view" if "view" in rsna_df.columns else None

    if view_col and "laterality" in rsna_df.columns:
        for (pid, lat), grp in rsna_df.groupby(["patient_id", "laterality"]):
            cc_rows  = grp[grp[view_col] == "CC"]
            mlo_rows = grp[grp[view_col] == "MLO"]
            label    = int(grp["cancer"].max())
            if len(cc_rows) > 0 and len(mlo_rows) > 0:
                cases.append({
                    "patient_id":  pid,
                    "laterality":  lat,
                    "cc_img":      cc_rows.iloc[0]["image_id"],
                    "mlo_img":     mlo_rows.iloc[0]["image_id"],
                    "label":       label,
                    "has_pair":    True,
                })
            else:
                # Single view fallback — duplicate for both inputs
                any_row = grp.iloc[0]
                cases.append({
                    "patient_id":  pid,
                    "laterality":  lat,
                    "cc_img":      any_row["image_id"],
                    "mlo_img":     any_row["image_id"],
                    "label":       label,
                    "has_pair":    False,
                })
    else:
        # Dataset doesn't have view column — fall back to single-view
        logger.warning("No 'view' column found — using single-view mode.")
        for _, row in rsna_df.iterrows():
            cases.append({
                "patient_id":  row["patient_id"],
                "laterality":  row.get("laterality", "L"),
                "cc_img":      row["image_id"],
                "mlo_img":     row["image_id"],
                "label":       int(row["cancer"]),
                "has_pair":    False,
            })

    cases_df = pd.DataFrame(cases)
    paired   = cases_df["has_pair"].sum()
    logger.info("Multi-view pairs built: %d total (%d with CC+MLO, %d single-view)",
                len(cases_df), paired, len(cases_df) - paired)

    train_cases, val_cases = train_test_split(
        cases_df, test_size=0.15,
        stratify=cases_df["label"], random_state=seed,
    )
    logger.info("Train cases: %d | Val cases: %d",
                len(train_cases), len(val_cases))

    # ── Load VinDr external validation ────────────────────────────────────────
    vindr_csv = vindr_dir / "breast-level_annotations.csv"
    vindr_df  = pd.read_csv(vindr_csv)
    bc        = "breast_birads" if "breast_birads" in vindr_df.columns else "birads"
    vindr_df["label"] = vindr_df[bc].map({
        "BI-RADS 1": 0, "BI-RADS 2": 0,
        "BI-RADS 4": 1, "BI-RADS 5": 1,
        1: 0, 2: 0, 4: 1, 5: 1,
    })
    vindr_df = vindr_df.dropna(subset=["label"])
    split_col = "split" if "split" in vindr_df.columns else None
    if split_col:
        vindr_ext = vindr_df[vindr_df[split_col] == "test"].reset_index(drop=True)
    else:
        _, vindr_ext = train_test_split(
            vindr_df, test_size=0.2, stratify=vindr_df["label"], random_state=seed
        )
    logger.info("VinDr external val: %d images | cancer: %.1f%%",
                len(vindr_ext), 100 * vindr_ext["label"].mean())

    # ── Innovation 5: Progressive resizing transforms ──────────────────────────
    IMGNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def make_train_tf(size):
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize(*IMGNET),
        ])

    def make_val_tf(size=512):
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(*IMGNET),
        ])

    # Progressive resizing schedule:
    # Phase 1 (epochs 1-5):        256×256
    # Phase 2 first half:           384×384
    # Phase 2 second half:          512×512
    def get_size_for_epoch(epoch, p1_epochs, p2_epochs, is_phase2):
        if not is_phase2:
            return 256
        midpoint = p2_epochs // 2
        if epoch <= midpoint:
            return 384
        return 512

    # ── Dataset classes ────────────────────────────────────────────────────────
    class MultiViewDataset(Dataset):
        def __init__(self, cases_df, img_dir, transform, size):
            self.cases    = cases_df.reset_index(drop=True)
            self.img_dir  = Path(img_dir)
            self.transform = transform
            self.size     = size

        def _load(self, patient_id, image_id):
            path = self.img_dir / "train_images" / str(patient_id) / f"{image_id}.dcm"
            try:
                return _dicom_to_rgb(str(path))
            except Exception as e:
                logger.warning("Load error %s: %s", path.name, e)
                return Image.new("RGB", (self.size, self.size), 0)

        def __len__(self):
            return len(self.cases)

        def __getitem__(self, idx):
            row    = self.cases.iloc[idx]
            cc_img = self._load(row["patient_id"], row["cc_img"])
            mlo_img = self._load(row["patient_id"], row["mlo_img"])
            label  = int(row["label"])
            return (
                self.transform(cc_img),
                self.transform(mlo_img),
                label,
            )

    class VinDrDataset(Dataset):
        def __init__(self, df, img_dir, transform):
            self.df        = df.reset_index(drop=True)
            self.img_dir   = Path(img_dir)
            self.transform = transform

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row    = self.df.iloc[idx]
            study  = str(row.get("study_id", ""))
            img_id = str(row.get("image_id", ""))
            label  = int(row["label"])
            for ext in [".dicom", ".dcm"]:
                path = self.img_dir / "images" / study / f"{img_id}{ext}"
                if path.exists():
                    break
            try:
                img = _dicom_to_rgb(str(path))
            except Exception:
                img = Image.new("RGB", (512, 512), 0)
            return self.transform(img), label

    val_tf_512 = make_val_tf(512)

    # ── Class weight and Focal Loss ────────────────────────────────────────────
    n_pos      = int(train_cases["label"].sum())
    n_neg      = len(train_cases) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    logger.info("Class weight: %.1f (cancer: %.1f%%)",
                pos_weight.item(), 100 * n_pos / len(train_cases))

    # ── Inline model definitions (no file mounting needed) ──────────────────
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models
    from torchvision.models import EfficientNet_B4_Weights

    class FocalLoss(nn.Module):
        def __init__(self, alpha=0.25, gamma=2.0, pos_weight=None, label_smoothing=0.1):
            super().__init__()
            self.alpha = alpha; self.gamma = gamma
            self.pos_weight = pos_weight; self.label_smoothing = label_smoothing
        def forward(self, logits, targets):
            ce = F.cross_entropy(logits, targets, weight=self.pos_weight,
                                 label_smoothing=self.label_smoothing, reduction="none")
            pt = torch.exp(-ce)
            return (self.alpha * (1 - pt) ** self.gamma * ce).mean()

    class ViewAttentionFusion(nn.Module):
        def __init__(self, dim=1792):
            super().__init__()
            self.gate = nn.Sequential(
                nn.Linear(dim*2, dim//4), nn.ReLU(inplace=True),
                nn.Dropout(0.2), nn.Linear(dim//4, 2))
            self.residual_w = nn.Parameter(torch.tensor(0.5))
        def forward(self, cc, mlo):
            w = torch.softmax(self.gate(torch.cat([cc, mlo], -1)), -1)
            att = w[:,0:1]*cc + w[:,1:2]*mlo
            s   = torch.sigmoid(self.residual_w)
            return s*att + (1-s)*0.5*(cc+mlo)

    class MultiViewMammogramClassifier(nn.Module):
        def __init__(self, pretrained=True, freeze_backbone=False, dropout_rate=0.4):
            super().__init__()
            weights = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
            bb = models.efficientnet_b4(weights=weights)
            self.features = bb.features; self.avgpool = bb.avgpool
            if freeze_backbone:
                for p in self.features.parameters(): p.requires_grad = False
            self.fusion = ViewAttentionFusion(1792)
            self.classifier = nn.Sequential(
                nn.BatchNorm1d(1792), nn.Dropout(dropout_rate),
                nn.Linear(1792, 512), nn.ReLU(inplace=True),
                nn.BatchNorm1d(512), nn.Dropout(dropout_rate*0.75),
                nn.Linear(512, 2))
        def encode(self, x):
            return torch.flatten(self.avgpool(self.features(x)), 1)
        def forward(self, cc, mlo):
            logits = self.classifier(self.fusion(self.encode(cc), self.encode(mlo)))
            return {"logits": logits, "probs": torch.softmax(logits, 1)}
        def forward_single(self, x):
            return self.forward(x, x)

    # Innovation 2: Focal Loss
    def make_criterion():
        return FocalLoss(
            alpha           = focal_alpha,
            gamma           = focal_gamma,
            pos_weight      = torch.tensor(
                [1.0, pos_weight.item()], device=device
            ),
            label_smoothing = 0.1,
        )

    # ── Training epoch (AMP + multi-view) ─────────────────────────────────────
    def run_train_epoch(model, loader, criterion, optimizer, scheduler, scaler):
        """Innovation 3: AMP mixed precision training."""
        model.train()
        total_loss = tp = total = pos = 0
        with torch.enable_grad():
            for cc_imgs, mlo_imgs, labels in loader:
                cc_imgs  = cc_imgs.to(device, non_blocking=True)
                mlo_imgs = mlo_imgs.to(device, non_blocking=True)
                labels   = labels.long().to(device, non_blocking=True)

                # AMP autocast
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out  = model(cc_imgs, mlo_imgs)
                    loss = criterion(out["logits"], labels)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                preds       = out["logits"].argmax(1)
                total      += labels.size(0)
                total_loss += loss.item() * labels.size(0)
                mask        = (labels == 1)
                tp         += (preds[mask] == 1).sum().item()
                pos        += mask.sum().item()

        return total_loss / max(total, 1), tp / max(pos, 1)

    def run_eval_epoch(model, loader, is_multiview=True):
        """Eval on multi-view or single-view loader."""
        model.eval()
        all_probs, all_labels = [], []
        with torch.inference_mode():
            for batch in loader:
                if is_multiview:
                    cc_imgs, mlo_imgs, labels = batch
                    cc_imgs  = cc_imgs.to(device)
                    mlo_imgs = mlo_imgs.to(device)
                    out = model(cc_imgs, mlo_imgs)
                else:
                    imgs, labels = batch
                    imgs = imgs.to(device)
                    out  = model.forward_single(imgs)
                probs = out["probs"][:, 1].cpu().numpy()
                all_probs.extend(probs.tolist())
                all_labels.extend(labels.numpy().tolist())
        return all_labels, all_probs

    def save_checkpoint(model, optimizer, epoch, metrics, path):
        torch.save({
            "epoch":      epoch,
            "state_dict": model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "metrics":    metrics,
        }, path)

    # ── Phase 1: Frozen backbone, 256×256 ─────────────────────────────────────
    if not skip_phase1:
        logger.info("\n" + "─" * 70)
        logger.info("  PHASE 1 — Head only, 256×256 (%d epochs)", phase1_epochs)
        logger.info("─" * 70)

        model = MultiViewMammogramClassifier(
            pretrained=True, freeze_backbone=True
        ).to(device)
        criterion = make_criterion()
        optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=phase1_lr, weight_decay=1e-4,
        )
        scaler = torch.cuda.amp.GradScaler()

        train_ds = MultiViewDataset(train_cases, rsna_dir, make_train_tf(256), 256)
        val_ds   = MultiViewDataset(val_cases,   rsna_dir, val_tf_512, 512)
        train_loader = DataLoader(train_ds, batch_size, True,  num_workers=num_workers, pin_memory=True)
        val_loader   = DataLoader(val_ds,   batch_size, False, num_workers=num_workers, pin_memory=True)

        scheduler = OneCycleLR(
            optimizer, max_lr=phase1_lr * 3,
            steps_per_epoch=len(train_loader), epochs=phase1_epochs, pct_start=0.3,
        )

        best_auc = 0.0
        for epoch in range(1, phase1_epochs + 1):
            t0 = time.time()
            tr_loss, tr_sens = run_train_epoch(
                model, train_loader, criterion, optimizer, scheduler, scaler
            )
            vl_labels, vl_probs = run_eval_epoch(model, val_loader)
            vl_m = compute_metrics(vl_labels, vl_probs)
            logger.info(
                "P1 E%02d | 256px | loss=%.4f tr_sens=%.3f | RSNA AUC=%.4f sens=%.3f | %.0fs",
                epoch, tr_loss, tr_sens,
                vl_m["auc"], vl_m["sensitivity"], time.time() - t0,
            )
            if vl_m["auc"] > best_auc:
                best_auc = vl_m["auc"]
                save_checkpoint(model, optimizer, epoch, vl_m,
                                f"{OUT_DIR}/mammogram_phase1.pth")
                logger.info("  ✓ Phase 1 checkpoint (AUC=%.4f)", best_auc)
        out_vol.commit()
        logger.info("Phase 1 complete. Best AUC: %.4f", best_auc)

    # ── Phase 2: Full fine-tuning, progressive resizing ───────────────────────
    logger.info("\n" + "─" * 70)
    logger.info("  PHASE 2 — Full fine-tuning, progressive resizing (%d epochs)",
                phase2_epochs)
    logger.info("  Epochs 1–%-2d : 256×256", phase2_epochs // 3)
    logger.info("  Epochs %-2d–%-2d : 384×384",
                phase2_epochs // 3 + 1, phase2_epochs * 2 // 3)
    logger.info("  Epochs %-2d–%-2d : 512×512",
                phase2_epochs * 2 // 3 + 1, phase2_epochs)
    logger.info("─" * 70)

    model = MultiViewMammogramClassifier(pretrained=False, freeze_backbone=False).to(device)
    phase1_ckpt = f"{OUT_DIR}/mammogram_phase1.pth"
    if Path(phase1_ckpt).exists():
        ckpt = torch.load(phase1_ckpt, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        logger.info("Loaded Phase 1 checkpoint (AUC=%.4f)",
                    ckpt["metrics"].get("auc", 0))

    criterion = make_criterion()
    optimizer = AdamW(model.parameters(), lr=phase2_lr, weight_decay=1e-4)
    scaler    = torch.cuda.amp.GradScaler()

    # Build full train/val loaders at 512 (size updated per epoch below)
    val_ds_512   = MultiViewDataset(val_cases, rsna_dir, val_tf_512, 512)
    vindr_ds     = VinDrDataset(vindr_ext, vindr_dir, make_val_tf(512))
    val_loader   = DataLoader(val_ds_512, batch_size, False, num_workers=num_workers, pin_memory=True)
    vindr_loader = DataLoader(vindr_ds,   batch_size, False, num_workers=num_workers, pin_memory=True)

    # Scheduler needs total steps — compute with 512 loader
    train_ds_512    = MultiViewDataset(train_cases, rsna_dir, make_train_tf(512), 512)
    tmp_loader      = DataLoader(train_ds_512, batch_size, True, num_workers=num_workers)
    steps_per_epoch = len(tmp_loader)
    del tmp_loader, train_ds_512

    scheduler = OneCycleLR(
        optimizer, max_lr=max_lr,
        steps_per_epoch=steps_per_epoch,
        epochs=phase2_epochs, pct_start=0.3,
    )

    best_auc   = 0.0
    best_epoch = 0
    best_thr   = 0.5
    log_rows   = []

    # Milestone epochs for progressive resizing
    size_milestones = {
        1:                          256,
        phase2_epochs // 3 + 1:    384,
        phase2_epochs * 2 // 3 + 1: 512,
    }
    current_size  = 256
    train_loader  = DataLoader(
        MultiViewDataset(train_cases, rsna_dir, make_train_tf(256), 256),
        batch_size, True, num_workers=num_workers, pin_memory=True,
    )

    for epoch in range(1, phase2_epochs + 1):
        t0 = time.time()

        # Innovation 5: Progressive resizing — rebuild loader when size changes
        if epoch in size_milestones:
            new_size = size_milestones[epoch]
            if new_size != current_size:
                current_size = new_size
                logger.info("  → Resizing to %d×%d (epoch %d)",
                            current_size, current_size, epoch)
                train_loader = DataLoader(
                    MultiViewDataset(
                        train_cases, rsna_dir,
                        make_train_tf(current_size), current_size
                    ),
                    batch_size, True,
                    num_workers=num_workers, pin_memory=True,
                )

        tr_loss, tr_sens = run_train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler
        )

        # RSNA internal validation
        rsna_labels, rsna_probs = run_eval_epoch(model, val_loader)
        thr = youden_threshold(rsna_labels, rsna_probs)
        rsna_m = compute_metrics(rsna_labels, rsna_probs, threshold=thr)

        # VinDr external validation
        vindr_labels, vindr_probs = run_eval_epoch(
            model, vindr_loader, is_multiview=False
        )
        vindr_m = compute_metrics(vindr_labels, vindr_probs, threshold=thr)

        elapsed = time.time() - t0

        logger.info(
            "E%02d/%d [%3dpx] │ loss=%.4f sens=%.3f │ "
            "RSNA AUC=%.4f sens=%.3f spec=%.3f │ "
            "VinDr AUC=%.4f sens=%.3f spec=%.3f │ %.0fs",
            epoch, phase2_epochs, current_size, tr_loss, tr_sens,
            rsna_m["auc"],  rsna_m["sensitivity"],  rsna_m["specificity"],
            vindr_m["auc"], vindr_m["sensitivity"], vindr_m["specificity"],
            elapsed,
        )

        log_rows.append({
            "epoch": epoch, "size": current_size,
            "train_loss": tr_loss, "train_sens": tr_sens,
            "rsna_auc": rsna_m["auc"],   "rsna_sens": rsna_m["sensitivity"],
            "rsna_spec": rsna_m["specificity"], "rsna_ppv": rsna_m["ppv"],
            "rsna_npv": rsna_m["npv"],   "rsna_acc": rsna_m["accuracy"],
            "vindr_auc": vindr_m["auc"], "vindr_sens": vindr_m["sensitivity"],
            "vindr_spec": vindr_m["specificity"], "vindr_ppv": vindr_m["ppv"],
            "vindr_npv": vindr_m["npv"], "vindr_acc": vindr_m["accuracy"],
            "threshold": thr,
        })

        if rsna_m["auc"] > best_auc:
            best_auc   = rsna_m["auc"]
            best_epoch = epoch
            best_thr   = thr
            save_checkpoint(
                model, optimizer, epoch,
                {"rsna": rsna_m, "vindr": vindr_m, "threshold": thr},
                f"{OUT_DIR}/mammogram_weights.pth",
            )
            logger.info(
                "  ✓ Best checkpoint — RSNA AUC=%.4f  VinDr AUC=%.4f  [%dpx]",
                rsna_m["auc"], vindr_m["auc"], current_size,
            )
        out_vol.commit()

    # ── Final evaluation with bootstrap CI ────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("  FINAL EVALUATION (epoch %d checkpoint)", best_epoch)
    logger.info("=" * 70)

    ckpt = torch.load(f"{OUT_DIR}/mammogram_weights.pth", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    rsna_l,  rsna_p  = run_eval_epoch(model, val_loader)
    vindr_l, vindr_p = run_eval_epoch(model, vindr_loader, is_multiview=False)

    rsna_f  = compute_metrics(rsna_l,  rsna_p,  best_thr)
    vindr_f = compute_metrics(vindr_l, vindr_p, best_thr)
    rsna_ci  = bootstrap_auc_ci(rsna_l,  rsna_p)
    vindr_ci = bootstrap_auc_ci(vindr_l, vindr_p)

    gap = rsna_f["auc"] - vindr_f["auc"]

    logger.info("\n  RSNA 2022 (Internal validation — USA)")
    logger.info("  AUC:         %.4f  (95%% CI: %.4f–%.4f)", rsna_f["auc"], *rsna_ci)
    logger.info("  Sensitivity: %.1f%%", rsna_f["sensitivity"] * 100)
    logger.info("  Specificity: %.1f%%", rsna_f["specificity"] * 100)
    logger.info("  PPV: %.4f  NPV: %.4f", rsna_f["ppv"], rsna_f["npv"])

    logger.info("\n  VinDr-Mammo (External validation — Vietnam) ← key publication metric")
    logger.info("  AUC:         %.4f  (95%% CI: %.4f–%.4f)", vindr_f["auc"], *vindr_ci)
    logger.info("  Sensitivity: %.1f%%", vindr_f["sensitivity"] * 100)
    logger.info("  Specificity: %.1f%%", vindr_f["specificity"] * 100)
    logger.info("  PPV: %.4f  NPV: %.4f", vindr_f["ppv"], vindr_f["npv"])

    logger.info("\n  Generalisation gap: %.4f  (%s)",
                gap,
                "✓ Excellent (<0.05)" if gap < 0.05 else
                "⚠ Moderate (0.05–0.10)" if gap < 0.10 else
                "✗ Large — consider domain adaptation")

    results = {
        "best_epoch":    best_epoch,
        "threshold":     best_thr,
        "innovations":   [
            "Multi-view patient fusion (Siamese EfficientNet-B4 + ViewAttentionFusion)",
            f"Focal Loss (α={focal_alpha}, γ={focal_gamma})",
            "Mixed Precision Training (AMP GradScaler)",
            "Test-Time Augmentation (8 augments, in mammogram_inference.py)",
            "Progressive Resizing (256→384→512)",
        ],
        "rsna_internal": {
            **rsna_f, "auc_ci": rsna_ci,
        },
        "vindr_external": {
            **vindr_f, "auc_ci": vindr_ci,
        },
        "generalisation_gap": round(gap, 4),
    }

    with open(f"{OUT_DIR}/mammogram_training_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        w.writeheader(); w.writerows(log_rows)

    with open(f"{OUT_DIR}/mammogram_results.json", "w") as f:
        json.dump(results, f, indent=2)

    out_vol.commit()
    logger.info("\n  Saved: mammogram_weights.pth, training_log.csv, results.json")
    logger.info("=" * 70)
    return results


# ── Local entrypoint ───────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(
    phase1_epochs: int   = 5,
    phase2_epochs: int   = 15,
    batch_size:    int   = 8,
    phase2_lr:     float = 5e-5,
    max_lr:        float = 1e-3,
    focal_alpha:   float = 0.25,
    focal_gamma:   float = 2.0,
    skip_phase1:   bool  = False,
    debug:         bool  = False,
):
    print("=" * 70)
    print("  MedAI — Research-Grade Mammogram Training")
    print("  5 Innovations:")
    print("    1. Multi-view patient fusion (Siamese + Attention)")
    print(f"   2. Focal Loss (α={focal_alpha}, γ={focal_gamma})")
    print("    3. Mixed Precision AMP")
    print("    4. Test-Time Augmentation (at inference)")
    print("    5. Progressive Resizing (256→384→512)")
    print(f"  Train:  RSNA 2022  |  External val: VinDr-Mammo")
    print(f"  Debug:  {debug}")
    print("=" * 70)

    results = train.remote(
        phase1_epochs=phase1_epochs, phase2_epochs=phase2_epochs,
        batch_size=batch_size, phase2_lr=phase2_lr, max_lr=max_lr,
        focal_alpha=focal_alpha, focal_gamma=focal_gamma,
        skip_phase1=skip_phase1, debug=debug,
    )

    print("=" * 70)
    print("  Job running independently on Modal GPU.")
    print("  Your terminal and Mac can now be closed.")
    print()
    print("  Check progress:")
    print("  modal app logs " + str(call.object_id) if hasattr(call, "object_id") else "  modal.com/apps/relixsx/main")
    print()
    print("  When done, download weights:")
    print("  modal volume get mammogram-outputs mammogram_weights.pth model/mammogram_weights.pth")
    print("  modal volume get mammogram-outputs mammogram_results.json mammogram_results.json")
    print("=" * 70)
