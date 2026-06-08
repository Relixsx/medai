"""
train.py
────────
Training script for the BreastCancerClassifier (DenseNet-121).

What this file does
───────────────────
  1. Loads the BreastMNIST dataset (auto-downloaded via MedMNIST)
  2. Applies training augmentations from utils/preprocessing.py
  3. Fine-tunes the DenseNet-121 backbone + custom classifier head
  4. Validates after every epoch and tracks the best model
  5. Saves the best weights to model/weights.pth

Usage
─────
  # Basic — runs with all defaults
  python train.py

  # Custom — override any hyperparameter
  python train.py --epochs 30 --lr 1e-4 --batch-size 64 --freeze-backbone

Output
──────
  model/weights.pth     ← best checkpoint (loaded by inference.py)
  training_log.csv      ← per-epoch metrics for plotting

Dataset
───────
  PatchCamelyon / PCam  (HuggingFace — 1aurent/PatchCamelyon)
  - 327,680 training patches   (roughly balanced ~50/50)
  - 32,768  validation patches
  - 32,768  test patches
  - Binary labels: 0 = no tumour tissue,  1 = tumour tissue present
  - 96×96 px RGB H&E-stained histopathology patches
  - Sourced from Camelyon16 whole-slide images (lymph node sections)

Install dependencies
────────────────────
  pip install -r requirements.txt
  pip install datasets Pillow
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

# ── Project imports ──────────────────────────────────────────────────────────
# Insert project root so `model` and `utils` are importable regardless of
# where you invoke the script from.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from model.model import BreastCancerClassifier
from utils.preprocessing import build_training_transform, build_inference_transform

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         CONFIGURATION                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def parse_args() -> argparse.Namespace:
    """All hyperparameters are CLI-overridable — nothing is hardcoded."""
    p = argparse.ArgumentParser(
        description="Train BreastCancerClassifier on BreastMNIST",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Data ─────────────────────────────────────────────────────────────────
    p.add_argument("--data-dir",        type=str,   default="data",
                   help="Directory to download / cache PatchCamelyon")

    # ── Training ─────────────────────────────────────────────────────────────
    p.add_argument("--epochs",          type=int,   default=20,
                   help="Total training epochs")
    p.add_argument("--batch-size",      type=int,   default=32,
                   help="Samples per mini-batch")
    p.add_argument("--lr",              type=float, default=3e-4,
                   help="Initial learning rate for Adam optimizer")
    p.add_argument("--weight-decay",    type=float, default=1e-4,
                   help="L2 regularization strength")

    # ── Model ────────────────────────────────────────────────────────────────
    p.add_argument("--freeze-backbone", action="store_true",
                   help="Freeze DenseNet feature layers — train head only")
    p.add_argument("--dropout",         type=float, default=0.4,
                   help="Dropout rate in classifier head")

    # ── LR Scheduler ─────────────────────────────────────────────────────────
    p.add_argument("--lr-patience",     type=int,   default=4,
                   help="Epochs with no val-loss improvement before LR reduction")
    p.add_argument("--lr-factor",       type=float, default=0.5,
                   help="Multiply LR by this factor on plateau")

    # ── Output ───────────────────────────────────────────────────────────────
    p.add_argument("--weights-out",     type=str,   default="model/weights.pth",
                   help="Path to save the best model checkpoint")
    p.add_argument("--log-out",         type=str,   default="training_log.csv",
                   help="Path to save per-epoch metrics CSV")

    # ── Misc ─────────────────────────────────────────────────────────────────
    p.add_argument("--num-workers",     type=int,   default=4,
                   help="DataLoader worker threads")
    p.add_argument("--seed",            type=int,   default=42,
                   help="Random seed for reproducibility")
    p.add_argument("--early-stop",      type=int,   default=7,
                   help="Stop if val loss doesn't improve for N epochs (0 = off)")

    # ── Regularization fixes ──────────────────────────────────────────────────
    p.add_argument("--mixup-alpha",    type=float, default=0.4,
                   help="Beta distribution alpha for Mixup (0 = disabled)")
    p.add_argument("--label-smoothing", type=float, default=0.1,
                   help="Label smoothing for CrossEntropyLoss (0 = disabled)")

    # ── OneCycleLR ────────────────────────────────────────────────────────────
    p.add_argument("--max-lr",         type=float, default=3e-3,
                   help="Peak LR for OneCycleLR (typically 10x base lr)")

    # ── Deduplication ─────────────────────────────────────────────────────────
    p.add_argument("--deduplicate",    action="store_true",
                   help="Remove duplicate images from training set via MD5 hashing")

    return p.parse_args()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         DATASET                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def get_dataloaders(
    args: argparse.Namespace,
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """
    Stream PatchCamelyon from HuggingFace and return
    (train_loader, val_loader, test_loader, pos_weight).

    PatchCamelyon (PCam)
    ────────────────────
    327,680 train / 32,768 val / 32,768 test
    96×96 px RGB H&E-stained histopathology patches from lymph node sections.
    Label 0 = no tumour tissue in centre region.
    Label 1 = tumour tissue present in centre region.
    Dataset is roughly balanced (~50/50) so pos_weight will be close to 1.0.

    HuggingFace streaming
    ─────────────────────
    PCam is ~7 GB total. cache_dir stores the downloaded files locally so
    subsequent runs don't re-download. On first run this may take a few minutes
    depending on your connection speed.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets not installed. Run:  pip install datasets")
        sys.exit(1)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading PatchCamelyon from HuggingFace (cache: %s) ...", data_dir)
    logger.info("First run will download ~7 GB — subsequent runs use cache.")

    # ── Download / load all three splits ─────────────────────────────────────
    # cache_dir stores the Arrow files locally after first download.
    hf_train = load_dataset("1aurent/PatchCamelyon", split="train",
                            cache_dir=str(data_dir))
    hf_val   = load_dataset("1aurent/PatchCamelyon", split="valid",
                            cache_dir=str(data_dir))
    hf_test  = load_dataset("1aurent/PatchCamelyon", split="test",
                            cache_dir=str(data_dir))

    logger.info("Dataset splits  train=%d  val=%d  test=%d",
                len(hf_train), len(hf_val), len(hf_test))

    # ── Optional deduplication ────────────────────────────────────────────────
    if getattr(args, "deduplicate", False):
        hf_train = deduplicate_dataset(hf_train, split_name="train")

    # ── Compute pos_weight from training labels ───────────────────────────────
    # PCam is ~50/50 so pos_weight ≈ 1.0, but we still compute it correctly
    # in case the cached split has slight imbalance.
    all_labels  = hf_train["label"]                      # list of ints, fast column access
    n_benign    = all_labels.count(0)
    n_malignant = all_labels.count(1)
    pos_weight  = torch.tensor([n_benign / max(n_malignant, 1)], dtype=torch.float32)

    logger.info("Class balance  benign=%d  malignant=%d  → pos_weight=%.3f",
                n_benign, n_malignant, pos_weight.item())

    # ── Wrap HuggingFace datasets in PyTorch Dataset objects ──────────────────
    train_transform = build_training_transform()
    eval_transform  = build_inference_transform()

    train_ds = PCamDataset(hf_train, transform=train_transform)
    val_ds   = PCamDataset(hf_val,   transform=eval_transform)
    test_ds  = PCamDataset(hf_test,  transform=eval_transform)

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader, pos_weight


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         PCAM PYTORCH DATASET WRAPPER                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class PCamDataset(torch.utils.data.Dataset):
    """
    Wraps a HuggingFace PCam split into a standard PyTorch Dataset.

    HuggingFace datasets return dicts like {"image": PIL.Image, "label": int}.
    PyTorch DataLoader expects __len__ and __getitem__ returning (tensor, int).
    This class bridges that gap — it is the only PCam-specific code in the
    entire project. Everything else (model, inference, API) stays identical.

    Parameters
    ----------
    hf_dataset : HuggingFace Dataset split
    transform  : torchvision transform pipeline to apply to each image
    """

    def __init__(self, hf_dataset, transform) -> None:
        self.dataset   = hf_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sample = self.dataset[idx]

        # HuggingFace already gives us a PIL Image — convert to RGB in case
        # any patches are stored as RGBA or have an unexpected mode
        image = sample["image"].convert("RGB")
        label = int(sample["label"])

        # Apply the transform pipeline (resize → crop → normalize)
        # This is the same pipeline used by inference.py via ImagePreprocessor
        tensor = self.transform(image)   # → (3, 224, 224)

        return tensor, label


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         DEDUPLICATION                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def deduplicate_dataset(hf_dataset, split_name: str = "train"):
    """
    Remove duplicate images from a HuggingFace PCam split using MD5 hashing.

    The standard PCam dataset contains duplicate images across training samples.
    Duplicates cause the model to memorise specific patches rather than learning
    generalizable tissue patterns — directly causing the overfitting seen in
    earlier training runs. This function removes them.

    The Kaggle PCam competition version has duplicates removed (giving ~220K
    training samples vs the original 262K). This function replicates that
    cleaning step without requiring a Kaggle account.

    Parameters
    ----------
    hf_dataset  : HuggingFace Dataset split
    split_name  : for logging only

    Returns
    -------
    HuggingFace Dataset with duplicate images removed
    """
    import hashlib

    logger.info("Deduplicating %s split (%d samples) — this runs once...",
                split_name, len(hf_dataset))

    seen_hashes = set()
    keep_indices = []
    batch_size = 500   # process in batches for speed

    for start in range(0, len(hf_dataset), batch_size):
        end   = min(start + batch_size, len(hf_dataset))
        batch = hf_dataset[start:end]   # dict of lists — fast Arrow column access
        images = batch["image"]          # list of PIL Images

        for i, img in enumerate(images):
            # Hash the raw pixel bytes — identical images hash identically
            img_hash = hashlib.md5(img.tobytes()).hexdigest()
            if img_hash not in seen_hashes:
                seen_hashes.add(img_hash)
                keep_indices.append(start + i)

        if (start // batch_size) % 50 == 0:
            logger.info("  Hashed %d / %d samples...", end, len(hf_dataset))

    deduped  = hf_dataset.select(keep_indices)
    removed  = len(hf_dataset) - len(deduped)
    logger.info("Deduplication complete: removed %d duplicates, kept %d samples (%.1f%%)",
                removed, len(deduped), 100 * len(deduped) / len(hf_dataset))
    return deduped


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         ONE EPOCH                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def run_epoch(
    model:       nn.Module,
    loader:      DataLoader,
    criterion:   nn.Module,
    optimizer:   torch.optim.Optimizer | None,
    device:      torch.device,
    phase:       str,
    mixup_alpha: float = 0.0,
    scheduler    = None,                   # OneCycleLR — stepped per batch
) -> tuple[float, float, float]:
    """
    Run one complete pass over a DataLoader.

    Fix 2 — Mixup augmentation
    ──────────────────────────
    When mixup_alpha > 0 and phase == "train", each batch is blended with a
    randomly shuffled version of itself using a Beta(alpha, alpha) weight.
    This forces the model to learn smooth interpolations between patches,
    preventing it from memorising hard boundaries around training examples.

    Returns (avg_loss, accuracy, sensitivity).
    """
    import numpy as np

    is_train   = (phase == "train")
    use_mixup  = is_train and mixup_alpha > 0.0
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct    = 0
    total      = 0
    true_pos   = 0
    actual_pos = 0

    context = torch.enable_grad() if is_train else torch.inference_mode()

    with context:
        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.long().to(device, non_blocking=True)

            # ── Fix 2: Mixup ──────────────────────────────────────────────────
            if use_mixup:
                # Sample mixing weight from Beta distribution
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                # Randomly shuffle the batch to get mixing partners
                idx          = torch.randperm(images.size(0), device=device)
                mixed_images = lam * images + (1.0 - lam) * images[idx]
                labels_b     = labels[idx]

                output = model(mixed_images)
                # Mixed loss: weighted combination of both label sets
                loss = (lam       * criterion(output["logits"], labels) +
                        (1 - lam) * criterion(output["logits"], labels_b))
            else:
                output = model(images)
                loss   = criterion(output["logits"], labels)

            # ── Backward pass (training only) ─────────────────────────────────
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()       # OneCycleLR steps every batch

            # ── Accumulate metrics (always on original labels) ────────────────
            preds       = output["logits"].argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)
            total_loss += loss.item() * labels.size(0)

            malignant_mask = (labels == 1)
            true_pos      += (preds[malignant_mask] == 1).sum().item()
            actual_pos    += malignant_mask.sum().item()

    avg_loss    = total_loss / max(total, 1)
    accuracy    = correct    / max(total, 1)
    sensitivity = true_pos   / max(actual_pos, 1)

    return avg_loss, accuracy, sensitivity


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         CHECKPOINT SAVE                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def save_checkpoint(
    model:     nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch:     int,
    val_loss:  float,
    val_acc:   float,
    path:      str | Path,
) -> None:
    """
    Save model weights + training metadata to disk.

    The saved dict uses the key "state_dict" — exactly what
    inference.py's _load_weights() looks for when loading weights.
    The extra keys (optimizer, epoch, val_loss, val_acc) are ignored
    by inference.py but useful if you want to resume training later.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),    # ← inference.py reads this
            "optimizer":  optimizer.state_dict(),
            "epoch":      epoch,
            "val_loss":   val_loss,
            "val_acc":    val_acc,
        },
        path,
    )
    logger.info("  ✓ Best checkpoint saved → %s", path)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         CSV LOGGER                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class CSVLogger:
    """Writes one row per epoch to a CSV file so you can plot training curves."""

    FIELDS = [
        "epoch", "train_loss", "train_acc", "train_sens",
        "val_loss", "val_acc", "val_sens", "lr", "epoch_time_s",
    ]

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        # Write header on creation — overwrites any previous log file
        with open(self.path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=self.FIELDS).writeheader()

    def log(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v
                 for k, v in row.items()}
            )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         DEVICE RESOLUTION                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def resolve_device() -> torch.device:
    """Auto-detect best available device: CUDA → Apple MPS → CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         MAIN                                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def main() -> None:
    args   = parse_args()
    device = resolve_device()

    # ── Reproducibility ───────────────────────────────────────────────────────
    # Setting the seed ensures you get the same weight initializations,
    # data shuffling order, and dropout masks every run. Makes results comparable.
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    logger.info("═" * 58)
    logger.info("  Breast Cancer Classifier — Training Run (PCam)")
    logger.info("  Device      : %s", device)
    logger.info("  Epochs      : %d", args.epochs)
    logger.info("  Batch size  : %d", args.batch_size)
    logger.info("  LR          : %g", args.lr)
    logger.info("  Freeze      : %s", args.freeze_backbone)
    logger.info("  Mixup alpha : %.2f", args.mixup_alpha)
    logger.info("  Lbl smooth  : %.2f", args.label_smoothing)
    logger.info("  Max LR      : %g",   args.max_lr)
    logger.info("  Deduplicate : %s",   args.deduplicate)
    logger.info("  Output      : %s",   args.weights_out)
    logger.info("═" * 58)

    # ── Step 1 — Load data ────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, pos_weight = get_dataloaders(args)

    # ── Step 2 — Build model ──────────────────────────────────────────────────
    # Uses BreastCancerClassifier from model/model.py — the same class
    # that inference.py uses at prediction time.
    model = BreastCancerClassifier(
        pretrained=True,                        # start from ImageNet weights
        freeze_backbone=args.freeze_backbone,
        dropout_rate=args.dropout,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info("Parameters  trainable=%s / total=%s",
                f"{trainable:,}", f"{total:,}")

    # ── Step 3 — Loss function ────────────────────────────────────────────────
    # CrossEntropyLoss with class weights.
    # [1.0, pos_weight] = [benign weight, malignant weight]
    # The malignant class gets upweighted because:
    #   (a) it's the minority class
    #   (b) missing a malignant case is clinically much worse than a false alarm
    criterion = nn.CrossEntropyLoss(
        weight          = torch.tensor([1.0, pos_weight.item()], device=device),
        label_smoothing = args.label_smoothing,   # Fix 3: label smoothing
    )

    # ── Step 4 — Optimizer ────────────────────────────────────────────────────
    # Adam is used because it adapts the learning rate per parameter —
    # well suited for fine-tuning pretrained networks.
    # filter(...) skips frozen backbone parameters so they receive no updates.
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ── Step 5 — LR Scheduler ─────────────────────────────────────────────────
    # OneCycleLR ramps the LR up to max_lr then back down over all epochs.
    # This breaks out of bad local minima early (ramp up) then converges
    # precisely (ramp down). Proven to reach 97%+ on PCam in published work.
    # Must be stepped every BATCH — see run_epoch() for the scheduler.step() call.
    scheduler = OneCycleLR(
        optimizer,
        max_lr          = args.max_lr,
        steps_per_epoch = len(train_loader),   # batches per epoch
        epochs          = args.epochs,
        pct_start       = 0.3,                 # 30% of training ramps up
        anneal_strategy = "cos",
    )

    # ── Training state ────────────────────────────────────────────────────────
    csv_logger        = CSVLogger(args.log_out)
    best_val_sens     = 0.0       # track sensitivity, not loss
    epochs_no_improve = 0

    # ═══════════════════════════════════════════════════════════════════════════
    #  EPOCH LOOP
    # ═══════════════════════════════════════════════════════════════════════════
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # ── Train for one full epoch ───────────────────────────────────────────
        train_loss, train_acc, train_sens = run_epoch(
            model, train_loader, criterion, optimizer, device,
            phase="train", mixup_alpha=args.mixup_alpha,
            scheduler=scheduler,
        )

        # ── Validate (no weight updates) ──────────────────────────────────────
        val_loss, val_acc, val_sens = run_epoch(
            model, val_loader, criterion, None, device, phase="val"
        )

        elapsed    = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        # ── Print epoch summary ───────────────────────────────────────────────
        logger.info(
            "Epoch %2d/%d │ "
            "train  loss=%.4f  acc=%.3f  sens=%.3f │ "
            "val  loss=%.4f  acc=%.3f  sens=%.3f │ "
            "lr=%.1e  time=%.1fs",
            epoch, args.epochs,
            train_loss, train_acc, train_sens,
            val_loss,   val_acc,   val_sens,
            current_lr, elapsed,
        )

        # ── Log to CSV ────────────────────────────────────────────────────────
        csv_logger.log({
            "epoch":        epoch,
            "train_loss":   train_loss,
            "train_acc":    train_acc,
            "train_sens":   train_sens,
            "val_loss":     val_loss,
            "val_acc":      val_acc,
            "val_sens":     val_sens,
            "lr":           current_lr,
            "epoch_time_s": elapsed,
        })

        # ── Save if this is the best model so far ─────────────────────────────
        if val_sens > best_val_sens:
            best_val_sens     = val_sens
            epochs_no_improve = 0
            save_checkpoint(
                model, optimizer, epoch,
                val_loss, val_acc,
                path=args.weights_out,
            )
            logger.info("  ★ New best sensitivity: %.3f", best_val_sens)
        else:
            epochs_no_improve += 1
            logger.info("  No improvement (%d/%d before early stop)",
                        epochs_no_improve, args.early_stop or args.epochs)

        # ── Early stopping ────────────────────────────────────────────────────
        if args.early_stop > 0 and epochs_no_improve >= args.early_stop:
            logger.info(
                "Early stopping: no improvement for %d consecutive epochs.",
                args.early_stop,
            )
            break

    # ═══════════════════════════════════════════════════════════════════════════
    #  FINAL TEST EVALUATION
    #  Always uses the BEST checkpoint, not the final epoch's weights
    # ═══════════════════════════════════════════════════════════════════════════
    logger.info("─" * 58)
    logger.info("Reloading best checkpoint for final test evaluation...")

    best_ckpt = torch.load(args.weights_out, map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])

    test_loss, test_acc, test_sens = run_epoch(
        model, test_loader, criterion, None, device, phase="test"
    )

    logger.info("═" * 58)
    logger.info("  FINAL TEST RESULTS  (from epoch %d checkpoint)",
                best_ckpt["epoch"])
    logger.info("  Loss        : %.4f",       test_loss)
    logger.info("  Accuracy    : %.1f%%",     test_acc  * 100)
    logger.info("  Sensitivity : %.1f%%",     test_sens * 100)
    logger.info("─" * 58)
    logger.info("  Weights saved : %s",       args.weights_out)
    logger.info("  Training log  : %s",       args.log_out)
    logger.info("═" * 58)
    logger.info("  Run inference:")
    logger.info("    from model import BreastCancerInferencePipeline")
    logger.info("    p = BreastCancerInferencePipeline('%s')", args.weights_out)
    logger.info("    p.predict('slide.png')")
    logger.info("═" * 58)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
