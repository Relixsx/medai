"""
train_mammogram.py
───────────────────
Standalone EfficientNet-B4 mammogram training script.
Runs on any Linux machine with a GPU — no Modal, no cloud API needed.

Designed for vast.ai RTX 3090 (24GB) or any GPU with 16GB+ VRAM.

Usage
─────
  # Full training
  python train_mammogram.py

  # Debug mode (5% data, 2 epochs)
  python train_mammogram.py --debug

  # Resume Phase 2 from Phase 1 checkpoint
  python train_mammogram.py --skip-phase1

  # Custom paths
  python train_mammogram.py --rsna-dir /data/rsna --vindr-dir /data/vindr

Setup on vast.ai
─────────────────
  # 1. Rent instance
  #    GPU: RTX 3090 (24GB)  ~$0.30/hr
  #    Disk: 500GB
  #    Image: pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

  # 2. SSH in and install dependencies
  pip install pydicom pylibjpeg python-gdcm kaggle scikit-learn tqdm pandas

  # 3. Set Kaggle credentials
  mkdir -p ~/.kaggle
  echo '{"username":"relixsx","key":"your_key"}' > ~/.kaggle/kaggle.json
  chmod 600 ~/.kaggle/kaggle.json

  # 4. Run in tmux (survives disconnection)
  tmux new -s training
  python train_mammogram.py
  # Ctrl+B then D to detach — training keeps running
  # tmux attach -t training to reconnect

  # 5. When done, download weights
  scp -P PORT root@IP:/workspace/outputs/mammogram_weights.pth ./model/
  scp -P PORT root@IP:/workspace/outputs/mammogram_results.json ./
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

# Suppress pydicom deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import EfficientNet_B4_Weights

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s %(message)s",
    datefmt = "%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training.log"),
    ],
)
logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  MODEL DEFINITIONS                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight=None, label_smoothing=0.1):
        super().__init__()
        self.alpha           = alpha
        self.gamma           = gamma
        self.pos_weight      = pos_weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce   = F.cross_entropy(
            logits, targets,
            weight          = self.pos_weight,
            label_smoothing = self.label_smoothing,
            reduction       = "none",
        )
        pt   = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


class ViewAttentionFusion(nn.Module):
    """Soft-attention fusion of CC and MLO view features."""

    def __init__(self, dim=1792, dropout=0.2):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim // 4, 2),
        )
        self.residual_w = nn.Parameter(torch.tensor(0.5))

    def forward(self, cc_feat, mlo_feat):
        weights  = torch.softmax(
            self.gate(torch.cat([cc_feat, mlo_feat], dim=-1)), dim=-1
        )
        attended = weights[:, 0:1] * cc_feat + weights[:, 1:2] * mlo_feat
        simple   = 0.5 * cc_feat + 0.5 * mlo_feat
        w        = torch.sigmoid(self.residual_w)
        return w * attended + (1 - w) * simple


class MultiViewMammogramClassifier(nn.Module):
    """Siamese EfficientNet-B4 with attention-based CC+MLO view fusion."""

    def __init__(self, pretrained=True, freeze_backbone=False, dropout_rate=0.4):
        super().__init__()
        weights       = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        bb            = models.efficientnet_b4(weights=weights)
        self.features = bb.features
        self.avgpool  = bb.avgpool

        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False

        self.fusion     = ViewAttentionFusion(dim=1792)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(1792),
            nn.Dropout(dropout_rate),
            nn.Linear(1792, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate * 0.75),
            nn.Linear(512, 2),
        )

    def encode(self, x):
        return torch.flatten(self.avgpool(self.features(x)), 1)

    def forward(self, cc, mlo):
        logits = self.classifier(self.fusion(self.encode(cc), self.encode(mlo)))
        return {"logits": logits, "probs": torch.softmax(logits, 1)}

    def forward_single(self, x):
        return self.forward(x, x)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DICOM LOADER                                                               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def dicom_to_rgb(path: str) -> Image.Image:
    import pydicom
    from pydicom.pixels import apply_voi_lut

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


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  METRICS                                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    auc    = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.0
    cm     = confusion_matrix(y_true, y_pred)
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
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return float(thr[np.argmax(tpr - fpr)])


def bootstrap_auc_ci(y_true, y_prob, n=1000):
    rng  = np.random.default_rng(42)
    aucs = []
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, yp = y_true[idx], y_prob[idx]
        if len(set(yt)) > 1:
            aucs.append(roc_auc_score(yt, yp))
    return (
        round(float(np.percentile(aucs, 2.5)), 4),
        round(float(np.percentile(aucs, 97.5)), 4),
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DATA DOWNLOAD                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def download_rsna(rsna_dir: Path):
    if (rsna_dir / "train.csv").exists():
        logger.info("RSNA 2022 found in cache.")
        return

    logger.info("Downloading RSNA 2022 (~300 GB) to /tmp then unzipping...")
    os.makedirs(str(rsna_dir), exist_ok=True)

    subprocess.run([
        "kaggle", "competitions", "download",
        "-c", "rsna-breast-cancer-detection",
        "-p", "/tmp",
    ], check=True)

    import glob
    zips    = glob.glob("/tmp/*.zip")
    tmp_zip = zips[0] if zips else "/tmp/rsna-breast-cancer-detection.zip"

    logger.info("Unzipping RSNA to %s ...", rsna_dir)
    subprocess.run(["unzip", "-q", tmp_zip, "-d", str(rsna_dir)], check=True)
    os.remove(tmp_zip)
    logger.info("RSNA ready.")


def download_vindr(vindr_dir: Path, physionet_user: str, physionet_pass: str):
    if (vindr_dir / "breast-level_annotations.csv").exists():
        logger.info("VinDr-Mammo found in cache.")
        return

    logger.info("Downloading VinDr-Mammo from PhysioNet (~70 GB)...")
    os.makedirs(str(vindr_dir), exist_ok=True)

    # Download CSV annotations first (fast)
    for csv_file in ["breast-level_annotations.csv", "finding_annotations.csv"]:
        subprocess.run([
            "wget", "-N", "-c", "-q",
            f"--user={physionet_user}",
            f"--password={physionet_pass}",
            "-P", str(vindr_dir),
            f"https://physionet.org/files/vindr-mammo/1.0.0/{csv_file}",
        ], check=True)

    # Download DICOM images — skip HTML crawling
    subprocess.run([
        "wget", "-r", "-N", "-c", "-np", "-q",
        "--accept=*.dicom,*.dcm",
        "--reject=*.html,*.php,index*,robots*",
        f"--user={physionet_user}",
        f"--password={physionet_pass}",
        "-P", str(vindr_dir),
        "https://physionet.org/files/vindr-mammo/1.0.0/images/",
    ], check=True)

    # Move from nested wget path
    import shutil
    nested = vindr_dir / "physionet.org" / "files" / "vindr-mammo" / "1.0.0"
    if nested.exists():
        for item in nested.iterdir():
            shutil.move(str(item), str(vindr_dir / item.name))
        shutil.rmtree(str(vindr_dir / "physionet.org"))

    logger.info("VinDr-Mammo ready.")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DATASETS                                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class MultiViewDataset(Dataset):
    def __init__(self, cases_df, img_dir, transform, size):
        self.cases     = cases_df.reset_index(drop=True)
        self.img_dir   = Path(img_dir)
        self.transform = transform
        self.size      = size

    def _load(self, patient_id, image_id):
        path = self.img_dir / "train_images" / str(patient_id) / f"{image_id}.dcm"
        try:
            return dicom_to_rgb(str(path))
        except Exception as e:
            logger.warning("Load error %s: %s", path.name, e)
            return Image.new("RGB", (self.size, self.size), 0)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        row = self.cases.iloc[idx]
        return (
            self.transform(self._load(row["patient_id"], row["cc_img"])),
            self.transform(self._load(row["patient_id"], row["mlo_img"])),
            int(row["label"]),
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
        path   = None
        for ext in [".dicom", ".dcm"]:
            p = self.img_dir / "images" / study / f"{img_id}{ext}"
            if p.exists():
                path = p
                break
        try:
            img = dicom_to_rgb(str(path)) if path else Image.new("RGB", (512, 512), 0)
        except Exception:
            img = Image.new("RGB", (512, 512), 0)
        return self.transform(img), label


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  TRANSFORMS                                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

IMGNET_MEAN = [0.485, 0.456, 0.406]
IMGNET_STD  = [0.229, 0.224, 0.225]


def make_train_tf(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(IMGNET_MEAN, IMGNET_STD),
    ])


def make_val_tf(size=256):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMGNET_MEAN, IMGNET_STD),
    ])


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  TRAINING                                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def run_train_epoch(model, loader, criterion, optimizer, scheduler, scaler, device):
    model.train()
    total_loss = tp = total = pos = 0

    for cc_imgs, mlo_imgs, labels in loader:
        cc_imgs  = cc_imgs.to(device, non_blocking=True)
        mlo_imgs = mlo_imgs.to(device, non_blocking=True)
        labels   = labels.long().to(device, non_blocking=True)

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


def run_eval_epoch(model, loader, device, is_multiview=True):
    model.eval()
    all_probs, all_labels = [], []

    with torch.inference_mode():
        for batch in loader:
            if is_multiview:
                cc_imgs, mlo_imgs, labels = batch
                out = model(cc_imgs.to(device), mlo_imgs.to(device))
            else:
                imgs, labels = batch
                out = model.forward_single(imgs.to(device))
            all_probs.extend(out["probs"][:, 1].cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    return all_labels, all_probs


def save_checkpoint(model, optimizer, epoch, metrics, path):
    torch.save({
        "epoch":      epoch,
        "state_dict": model.state_dict(),
        "optimizer":  optimizer.state_dict(),
        "metrics":    metrics,
    }, path)
    logger.info("Checkpoint saved → %s", path)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def main():
    parser = argparse.ArgumentParser(description="MedAI Mammogram Training")
    parser.add_argument("--rsna-dir",        default="/workspace/data/rsna")
    parser.add_argument("--vindr-dir",       default="/workspace/data/vindr")
    parser.add_argument("--output-dir",      default="/workspace/outputs")
    parser.add_argument("--physionet-user",  default=os.getenv("PHYSIONET_USERNAME", ""))
    parser.add_argument("--physionet-pass",  default=os.getenv("PHYSIONET_PASSWORD", ""))
    parser.add_argument("--phase1-epochs",   type=int,   default=5)
    parser.add_argument("--phase2-epochs",   type=int,   default=15)
    parser.add_argument("--batch-size",      type=int,   default=16)
    parser.add_argument("--phase1-lr",       type=float, default=3e-4)
    parser.add_argument("--phase2-lr",       type=float, default=5e-5)
    parser.add_argument("--max-lr",          type=float, default=1e-3)
    parser.add_argument("--focal-alpha",     type=float, default=0.25)
    parser.add_argument("--focal-gamma",     type=float, default=2.0)
    parser.add_argument("--num-workers",     type=int,   default=4)
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--skip-phase1",     action="store_true")
    parser.add_argument("--debug",           action="store_true",
                        help="Use 5% of data and 2 epochs for testing")
    args = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────────────
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        logger.info("GPU : %s", torch.cuda.get_device_name(0))
        logger.info("VRAM: %.1f GB",
                    torch.cuda.get_device_properties(0).total_memory / 1e9)

    rsna_dir   = Path(args.rsna_dir)
    vindr_dir  = Path(args.vindr_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("  EfficientNet-B4 Mammogram Training — 5 Innovations")
    logger.info("  Train:  RSNA 2022 | External val: VinDr-Mammo")
    logger.info("  Debug:  %s", args.debug)
    logger.info("=" * 70)

    # ── Download data ─────────────────────────────────────────────────────────
    download_rsna(rsna_dir)
    if args.physionet_user:
        download_vindr(vindr_dir, args.physionet_user, args.physionet_pass)
    else:
        logger.warning("PHYSIONET_USERNAME not set — skipping VinDr download.")

    # ── Load RSNA labels ──────────────────────────────────────────────────────
    rsna_df = pd.read_csv(rsna_dir / "train.csv")
    logger.info("RSNA: %d images | cancer: %.1f%%",
                len(rsna_df), 100 * rsna_df["cancer"].mean())

    if args.debug:
        rsna_df         = rsna_df.sample(frac=0.05, random_state=args.seed).reset_index(drop=True)
        args.phase1_epochs = min(2, args.phase1_epochs)
        args.phase2_epochs = min(2, args.phase2_epochs)
        logger.info("DEBUG: %d samples", len(rsna_df))

    # ── Build multi-view pairs ────────────────────────────────────────────────
    logger.info("Building multi-view pairs...")
    cases = []
    if "view" in rsna_df.columns and "laterality" in rsna_df.columns:
        for (pid, lat), grp in rsna_df.groupby(["patient_id", "laterality"]):
            cc  = grp[grp["view"] == "CC"]
            mlo = grp[grp["view"] == "MLO"]
            lbl = int(grp["cancer"].max())
            if len(cc) > 0 and len(mlo) > 0:
                cases.append({"patient_id": pid, "laterality": lat,
                               "cc_img": cc.iloc[0]["image_id"],
                               "mlo_img": mlo.iloc[0]["image_id"],
                               "label": lbl})
            else:
                row = grp.iloc[0]
                cases.append({"patient_id": pid, "laterality": lat,
                               "cc_img": row["image_id"],
                               "mlo_img": row["image_id"],
                               "label": lbl})
    else:
        for _, row in rsna_df.iterrows():
            cases.append({"patient_id": row["patient_id"],
                          "laterality": row.get("laterality", "L"),
                          "cc_img": row["image_id"],
                          "mlo_img": row["image_id"],
                          "label": int(row["cancer"])})

    cases_df = pd.DataFrame(cases)
    train_df, val_df = train_test_split(
        cases_df, test_size=0.15, stratify=cases_df["label"], random_state=args.seed
    )
    logger.info("Train: %d | Val: %d", len(train_df), len(val_df))

    # ── Load VinDr labels ─────────────────────────────────────────────────────
    vindr_ext   = pd.DataFrame()
    vindr_csv   = vindr_dir / "breast-level_annotations.csv"
    if vindr_csv.exists():
        vindr_df  = pd.read_csv(vindr_csv)
        bc        = "breast_birads" if "breast_birads" in vindr_df.columns else "birads"
        vindr_df["label"] = vindr_df[bc].map(
            {"BI-RADS 1": 0, "BI-RADS 2": 0, "BI-RADS 4": 1, "BI-RADS 5": 1,
             1: 0, 2: 0, 4: 1, 5: 1}
        )
        vindr_df  = vindr_df.dropna(subset=["label"])
        split_col = "split" if "split" in vindr_df.columns else None
        if split_col:
            vindr_ext = vindr_df[vindr_df[split_col] == "test"].reset_index(drop=True)
        else:
            _, vindr_ext = train_test_split(
                vindr_df, test_size=0.2, stratify=vindr_df["label"],
                random_state=args.seed
            )
        logger.info("VinDr: %d images | cancer: %.1f%%",
                    len(vindr_ext), 100 * vindr_ext["label"].mean())
    else:
        logger.warning("VinDr CSV not found — external validation skipped.")

    # ── Class weight ──────────────────────────────────────────────────────────
    n_pos      = int(train_df["label"].sum())
    n_neg      = len(train_df) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    logger.info("Class weight: %.1f (cancer: %.1f%%)",
                pos_weight.item(), 100 * n_pos / len(train_df))

    # ── Progressive resizing schedule ─────────────────────────────────────────
    # Phase 1: 256×256
    # Phase 2 first third: 256×256
    # Phase 2 second third: 384×384
    # Phase 2 final third: 512×512 (if GPU memory allows) else 384×384
    def get_size(epoch, phase2_epochs, is_phase2):
        if not is_phase2:
            return 256
        third = phase2_epochs // 3
        if epoch <= third:
            return 256
        elif epoch <= 2 * third:
            return 384
        return 512

    val_tf_256 = make_val_tf(256)
    val_tf_512 = make_val_tf(512)

    def make_criterion():
        return FocalLoss(
            alpha           = args.focal_alpha,
            gamma           = args.focal_gamma,
            pos_weight      = torch.tensor([1.0, pos_weight.item()], device=device),
            label_smoothing = 0.1,
        )

    # ── PHASE 1 ───────────────────────────────────────────────────────────────
    if not args.skip_phase1:
        logger.info("\n" + "─" * 70)
        logger.info("  PHASE 1 — Head only, 256×256 (%d epochs)", args.phase1_epochs)
        logger.info("─" * 70)

        model     = MultiViewMammogramClassifier(pretrained=True, freeze_backbone=True).to(device)
        criterion = make_criterion()
        optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.phase1_lr, weight_decay=1e-4
        )
        scaler    = torch.cuda.amp.GradScaler()

        train_ds     = MultiViewDataset(train_df, rsna_dir, make_train_tf(256), 256)
        val_ds       = MultiViewDataset(val_df,   rsna_dir, val_tf_256, 256)
        train_loader = DataLoader(train_ds, args.batch_size, True,
                                  num_workers=args.num_workers, pin_memory=True)
        val_loader   = DataLoader(val_ds,   args.batch_size, False,
                                  num_workers=args.num_workers, pin_memory=True)

        scheduler = OneCycleLR(
            optimizer, max_lr=args.phase1_lr * 3,
            steps_per_epoch=len(train_loader),
            epochs=args.phase1_epochs, pct_start=0.3,
        )

        best_auc = 0.0
        for epoch in range(1, args.phase1_epochs + 1):
            t0 = time.time()
            tr_loss, tr_sens = run_train_epoch(
                model, train_loader, criterion, optimizer, scheduler, scaler, device
            )
            vl_labels, vl_probs = run_eval_epoch(model, val_loader, device)
            vl_m = compute_metrics(vl_labels, vl_probs)
            logger.info(
                "P1 E%02d/%d | loss=%.4f sens=%.3f | AUC=%.4f sens=%.3f | %.0fs",
                epoch, args.phase1_epochs, tr_loss, tr_sens,
                vl_m["auc"], vl_m["sensitivity"], time.time() - t0,
            )
            if vl_m["auc"] > best_auc:
                best_auc = vl_m["auc"]
                save_checkpoint(model, optimizer, epoch, vl_m,
                                output_dir / "mammogram_phase1.pth")

        logger.info("Phase 1 complete. Best AUC: %.4f", best_auc)

    # ── PHASE 2 ───────────────────────────────────────────────────────────────
    logger.info("\n" + "─" * 70)
    logger.info("  PHASE 2 — Full fine-tuning, progressive resizing (%d epochs)",
                args.phase2_epochs)
    logger.info("─" * 70)

    model     = MultiViewMammogramClassifier(pretrained=False, freeze_backbone=False).to(device)
    phase1_ckpt = output_dir / "mammogram_phase1.pth"
    if phase1_ckpt.exists():
        ckpt = torch.load(phase1_ckpt, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        logger.info("Loaded Phase 1 (AUC=%.4f)", ckpt["metrics"].get("auc", 0))

    criterion = make_criterion()
    optimizer = AdamW(model.parameters(), lr=args.phase2_lr, weight_decay=1e-4)
    scaler    = torch.cuda.amp.GradScaler()

    # Build val loaders
    val_ds_256   = MultiViewDataset(val_df, rsna_dir, val_tf_256, 256)
    val_loader   = DataLoader(val_ds_256, args.batch_size, False,
                              num_workers=args.num_workers, pin_memory=True)

    vindr_loader = None
    if len(vindr_ext) > 0:
        vindr_ds     = VinDrDataset(vindr_ext, vindr_dir, val_tf_256)
        vindr_loader = DataLoader(vindr_ds, args.batch_size, False,
                                  num_workers=args.num_workers, pin_memory=True)

    # Compute total steps for scheduler
    train_ds_tmp    = MultiViewDataset(train_df, rsna_dir, make_train_tf(256), 256)
    tmp_loader      = DataLoader(train_ds_tmp, args.batch_size, True, num_workers=0)
    steps_per_epoch = len(tmp_loader)
    del tmp_loader, train_ds_tmp

    scheduler = OneCycleLR(
        optimizer, max_lr=args.max_lr,
        steps_per_epoch=steps_per_epoch,
        epochs=args.phase2_epochs, pct_start=0.3,
    )

    best_auc    = 0.0
    best_epoch  = 0
    best_thr    = 0.5
    log_rows    = []
    current_size = 256
    train_loader = DataLoader(
        MultiViewDataset(train_df, rsna_dir, make_train_tf(256), 256),
        args.batch_size, True, num_workers=args.num_workers, pin_memory=True,
    )

    size_milestones = {
        1:                              256,
        args.phase2_epochs // 3 + 1:   384,
        args.phase2_epochs * 2 // 3 + 1: 512,
    }

    for epoch in range(1, args.phase2_epochs + 1):
        t0 = time.time()

        # Progressive resizing
        if epoch in size_milestones:
            new_size = size_milestones[epoch]
            if new_size != current_size:
                current_size = new_size
                logger.info("  → Resizing to %d×%d", current_size, current_size)
                train_loader = DataLoader(
                    MultiViewDataset(train_df, rsna_dir,
                                     make_train_tf(current_size), current_size),
                    args.batch_size, True,
                    num_workers=args.num_workers, pin_memory=True,
                )

        tr_loss, tr_sens = run_train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device
        )

        rsna_labels, rsna_probs = run_eval_epoch(model, val_loader, device)
        thr    = youden_threshold(rsna_labels, rsna_probs)
        rsna_m = compute_metrics(rsna_labels, rsna_probs, thr)

        vindr_str = ""
        vindr_m   = {}
        if vindr_loader:
            vl, vp  = run_eval_epoch(model, vindr_loader, device, is_multiview=False)
            vindr_m = compute_metrics(vl, vp, thr)
            vindr_str = f" | VinDr AUC={vindr_m['auc']:.4f} sens={vindr_m['sensitivity']:.3f}"

        logger.info(
            "E%02d/%d [%3dpx] | loss=%.4f sens=%.3f | RSNA AUC=%.4f sens=%.3f%s | %.0fs",
            epoch, args.phase2_epochs, current_size, tr_loss, tr_sens,
            rsna_m["auc"], rsna_m["sensitivity"], vindr_str, time.time() - t0,
        )

        log_rows.append({
            "epoch": epoch, "size": current_size,
            "train_loss": tr_loss, "train_sens": tr_sens,
            "rsna_auc": rsna_m["auc"], "rsna_sens": rsna_m["sensitivity"],
            "rsna_spec": rsna_m["specificity"],
            "vindr_auc": vindr_m.get("auc", 0),
            "vindr_sens": vindr_m.get("sensitivity", 0),
            "threshold": thr,
        })

        if rsna_m["auc"] > best_auc:
            best_auc   = rsna_m["auc"]
            best_epoch = epoch
            best_thr   = thr
            save_checkpoint(
                model, optimizer, epoch,
                {"rsna": rsna_m, "vindr": vindr_m, "threshold": thr},
                output_dir / "mammogram_weights.pth",
            )
            logger.info("  ✓ Best checkpoint (AUC=%.4f)", best_auc)

    # ── Final evaluation ──────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("  FINAL EVALUATION (epoch %d)", best_epoch)
    logger.info("=" * 70)

    ckpt = torch.load(output_dir / "mammogram_weights.pth", map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    rsna_l, rsna_p = run_eval_epoch(model, val_loader, device)
    rsna_f         = compute_metrics(rsna_l, rsna_p, best_thr)
    rsna_ci        = bootstrap_auc_ci(rsna_l, rsna_p)

    logger.info("RSNA (internal): AUC=%.4f (95%% CI: %.4f–%.4f) sens=%.1f%% spec=%.1f%%",
                rsna_f["auc"], *rsna_ci,
                rsna_f["sensitivity"] * 100, rsna_f["specificity"] * 100)

    vindr_f  = {}
    vindr_ci = (0, 0)
    if vindr_loader:
        vl, vp  = run_eval_epoch(model, vindr_loader, device, is_multiview=False)
        vindr_f = compute_metrics(vl, vp, best_thr)
        vindr_ci = bootstrap_auc_ci(vl, vp)
        gap      = rsna_f["auc"] - vindr_f["auc"]
        logger.info("VinDr (external): AUC=%.4f (95%% CI: %.4f–%.4f) sens=%.1f%% spec=%.1f%%",
                    vindr_f["auc"], *vindr_ci,
                    vindr_f["sensitivity"] * 100, vindr_f["specificity"] * 100)
        logger.info("Generalisation gap: %.4f  (%s)",
                    gap,
                    "✓ Excellent" if gap < 0.05 else "⚠ Moderate" if gap < 0.10 else "✗ Large")

    # ── Save results ──────────────────────────────────────────────────────────
    with open(output_dir / "mammogram_training_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        w.writeheader()
        w.writerows(log_rows)

    results = {
        "best_epoch": best_epoch,
        "threshold":  best_thr,
        "rsna_internal":  {**rsna_f, "auc_ci": rsna_ci},
        "vindr_external": {**vindr_f, "auc_ci": vindr_ci} if vindr_f else {},
        "generalisation_gap": round(rsna_f["auc"] - vindr_f.get("auc", rsna_f["auc"]), 4),
    }
    with open(output_dir / "mammogram_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info("\nSaved to %s:", output_dir)
    logger.info("  mammogram_weights.pth")
    logger.info("  mammogram_training_log.csv")
    logger.info("  mammogram_results.json")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
