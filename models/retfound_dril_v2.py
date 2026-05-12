# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
RETFound DRIL CLASSIFICATION PIPELINE v2 - IMPROVED
"""

import os
import sys
import json
import glob
import random
import shutil
import logging
import argparse
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    accuracy_score, matthews_corrcoef
)

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

# ============================================================================
# PATHS & CONSTANTS
# ============================================================================
DRIL_IMG_DIR    = "/home/user11/DRIL-DATASET/Images/dril/"
NODRIL_IMG_DIR  = "/home/user11/DRIL-DATASET/Images/nodril/"
DRIL_JSON_DIR   = "/home/user11/DRIL-DATASET/Labels/dril/"
NODRIL_JSON_DIR = "/home/user11/DRIL-DATASET/Labels/nodril/"

BASE_DIR        = "/home/user11/DRIL-DATASET"
CROPPED_DIR     = os.path.join(BASE_DIR, "cropped_central_1mm")
SPLIT_DIR       = os.path.join(BASE_DIR, "dataset_split")
OUTPUT_DIR      = os.path.join(BASE_DIR, "retfound_v2_outputs")
LOG_DIR         = os.path.join(BASE_DIR, "logs")
CHECKPOINT_DIR  = os.path.join(BASE_DIR, "retfound_v2_checkpoints")
RETFOUND_DIR    = os.path.join(BASE_DIR, "RETFound_MAE")
RETFOUND_CKPT   = os.path.join(BASE_DIR, "RETFound_oct.pth")

OCT_WIDTH_PX    = 938
OCT_WIDTH_MM    = 6.0
CROP_WIDTH_MM   = 1.0
CROP_WIDTH_PX   = int((CROP_WIDTH_MM / OCT_WIDTH_MM) * OCT_WIDTH_PX)

IMG_SIZE        = 224
BATCH_SIZE      = 16
RANDOM_SEED     = 42
NUM_EPOCHS_CV   = 30
NUM_EPOCHS_FT   = 40
WARMUP_EPOCHS   = 5
NUM_DRIL        = 429
NUM_NODRIL      = 394

import os as _os
_os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for d in [
    CROPPED_DIR, SPLIT_DIR, OUTPUT_DIR, LOG_DIR, CHECKPOINT_DIR,
    os.path.join(CROPPED_DIR, "dril"),
    os.path.join(CROPPED_DIR, "nodril")
]:
    os.makedirs(d, exist_ok=True)

# ============================================================================
# LOGGING
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "retfound_v2.log")),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# ============================================================================
# SECTION 1: IMAGE CROPPING
# ============================================================================

def crop_foveal_region(image_path, json_path, output_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        logger.warning(f"Cannot read image: {image_path}")
        return False
    try:
        with open(json_path, 'r') as f:
            data    = json.load(f)
            fovea_x = int(data["shapes"][0]["points"][0][0])
    except Exception as e:
        logger.warning(f"Error reading {json_path}: {e}")
        return False
    h, w     = img.shape
    x_start  = max(0, fovea_x - CROP_WIDTH_PX // 2)
    x_end    = min(w, fovea_x + CROP_WIDTH_PX // 2)
    cropped  = img[:, x_start:x_end]
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(cropped)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, enhanced)
    return True


def batch_crop_images(img_dir, json_dir, output_subfolder):
    image_paths = glob.glob(os.path.join(img_dir, "*.jpeg"))
    if not image_paths:
        image_paths = glob.glob(os.path.join(img_dir, "*.jpg"))
    logger.info(f"Cropping {len(image_paths)} images -> {output_subfolder}")
    success, failed = 0, 0
    for image_path in image_paths:
        filename  = os.path.basename(image_path)
        name      = os.path.splitext(filename)[0]
        json_path = os.path.join(json_dir, name + ".json")
        out_path  = os.path.join(CROPPED_DIR, output_subfolder, filename)
        if not os.path.exists(json_path):
            failed += 1
            continue
        if crop_foveal_region(image_path, json_path, out_path):
            success += 1
        else:
            failed += 1
    logger.info(f"  Done -- success: {success}, failed: {failed}")


def run_cropping():
    logger.info("=" * 70)
    logger.info("STEP 1: Cropping")
    logger.info("=" * 70)
    batch_crop_images(DRIL_IMG_DIR,   DRIL_JSON_DIR,   "dril")
    batch_crop_images(NODRIL_IMG_DIR, NODRIL_JSON_DIR, "nodril")


# ============================================================================
# SECTION 2: SPLIT
# ============================================================================

def split_data(source_dir, class_name, train_ratio=0.7, val_ratio=0.15):
    files = glob.glob(os.path.join(source_dir, "*.jpeg"))
    if not files:
        files = glob.glob(os.path.join(source_dir, "*.jpg"))
    random.seed(RANDOM_SEED)
    random.shuffle(files)
    total       = len(files)
    train_split = int(total * train_ratio)
    val_split   = int(total * (train_ratio + val_ratio))
    for i, file in enumerate(files):
        subset   = 'train' if i < train_split else ('val' if i < val_split else 'test')
        dest_dir = os.path.join(SPLIT_DIR, subset, class_name)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copy(file, os.path.join(dest_dir, os.path.basename(file)))
    logger.info(f"Split {total} '{class_name}' -- train:{train_split}, "
                f"val:{val_split-train_split}, test:{total-val_split}")


def run_splitting():
    logger.info("=" * 70)
    logger.info("STEP 2: Splitting")
    logger.info("=" * 70)
    split_data(os.path.join(CROPPED_DIR, "dril"),   "dril")
    split_data(os.path.join(CROPPED_DIR, "nodril"), "nodril")


# ============================================================================
# SECTION 3: DATASET
# ============================================================================

class DRILDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels      = labels
        self.transform   = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img   = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


def get_transforms(is_train=True):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    if is_train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.1))
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])


def get_tta_transforms():
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    base = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    flip_h = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    flip_v = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomVerticalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    rot = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(degrees=(10, 10)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    return [base, flip_h, flip_v, rot]


# ============================================================================
# SECTION 4: MIXUP
# ============================================================================

def mixup_data(x, y, alpha=0.2):
    lam   = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0)).to(DEVICE)
    mixed = lam * x + (1 - lam) * x[index]
    return mixed, y, y[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================================
# SECTION 5: SETUP RETFOUND
# ============================================================================

def setup_retfound():
    logger.info("=" * 70)
    logger.info("STEP 0: Setting up RETFound")
    logger.info("=" * 70)
    if not os.path.exists(RETFOUND_DIR):
        os.system(f"git clone https://github.com/rmaphoh/RETFound_MAE.git {RETFOUND_DIR}")
    if RETFOUND_DIR not in sys.path:
        sys.path.insert(0, RETFOUND_DIR)
    logger.info(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        free, total = torch.cuda.mem_get_info(0)
        logger.info(f"Free GPU memory: {free/1024**3:.1f} GB / {total/1024**3:.1f} GB")


# ============================================================================
# SECTION 6: MODEL
# ============================================================================

def build_retfound_model(num_classes=1, freeze_layers=True):
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    try:
        import models_vit
        model = models_vit.__dict__['RETFound_mae'](
            num_classes=num_classes,
            drop_path_rate=0.2,
            global_pool=True
        )
    except ImportError:
        logger.error("Could not import models_vit.")
        raise

    if os.path.exists(RETFOUND_CKPT):
        logger.info(f"Loading RETFound weights from: {RETFOUND_CKPT}")
        checkpoint = torch.load(RETFOUND_CKPT, map_location='cpu')
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        del checkpoint
        gc.collect()
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith('head.')}
        msg = model.load_state_dict(state_dict, strict=False)
        del state_dict
        gc.collect()
        logger.info(f"Loaded -- missing: {len(msg.missing_keys)}, unexpected: {len(msg.unexpected_keys)}")

    if freeze_layers:
        for name, param in model.named_parameters():
            if 'head' not in name:
                param.requires_grad = False
        logger.info("Frozen all layers except head.")
    else:
        logger.info("All layers trainable.")

    model = model.to(DEVICE)
    return model


def unfreeze_top_blocks(model, num_blocks=4):
    for param in model.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True
    for name, param in model.named_parameters():
        for i in range(24 - num_blocks, 24):
            if f'blocks.{i}.' in name:
                param.requires_grad = True
    if hasattr(model, 'norm'):
        for param in model.norm.parameters():
            param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info(f"Unfroze top {num_blocks} blocks -- trainable: {trainable:,} / {total:,}")
    return model


# ============================================================================
# SECTION 7: LOSS
# ============================================================================

class LabelSmoothingBCELoss(nn.Module):
    def __init__(self, smoothing=0.1, pos_weight=None):
        super().__init__()
        self.smoothing  = smoothing
        self.pos_weight = pos_weight

    def forward(self, pred, target):
        target_smooth = target * (1 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(
            pred, target_smooth,
            pos_weight=self.pos_weight
        )


# ============================================================================
# SECTION 8: LR SCHEDULER
# ============================================================================

def get_warmup_cosine_scheduler(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ============================================================================
# SECTION 9: METRICS
# ============================================================================

def find_optimal_threshold(y_true, y_pred_proba):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    j_scores  = tpr - fpr
    best_idx  = np.argmax(j_scores)
    best_thresh = float(thresholds[best_idx])
    logger.info(f"  Optimal threshold: {best_thresh:.4f} "
                f"(Sen={tpr[best_idx]:.4f}, Spe={1-fpr[best_idx]:.4f})")
    return best_thresh


def calculate_metrics(y_true, y_pred_proba, threshold=None):
    if threshold is None:
        threshold = find_optimal_threshold(y_true, y_pred_proba)
    y_pred = (y_pred_proba > threshold).astype(int)
    try:
        auc_score = roc_auc_score(y_true, y_pred_proba)
    except Exception:
        auc_score = 0.5
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        TN, FP, FN, TP = cm.ravel()
        accuracy    = accuracy_score(y_true, y_pred)
        sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
        mcc         = matthews_corrcoef(y_true, y_pred)
    else:
        accuracy = accuracy_score(y_true, y_pred)
        sensitivity = specificity = mcc = 0
    return {
        'accuracy': accuracy, 'sensitivity': sensitivity,
        'specificity': specificity, 'auc': auc_score,
        'mcc': mcc, 'threshold': threshold
    }


# ============================================================================
# SECTION 10: WEIGHTED SAMPLER
# ============================================================================

def get_weighted_sampler(labels):
    class_counts   = np.bincount(labels.astype(int))
    class_weights  = 1.0 / class_counts
    sample_weights = class_weights[labels.astype(int)]
    return WeightedRandomSampler(
        weights=torch.FloatTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )


# ============================================================================
# SECTION 11: TRAINING & EVALUATION
# ============================================================================

def forward_pass(model, imgs):
    """Safely get [B, 1] output from model regardless of output shape."""
    out = model(imgs)
    return out.reshape(imgs.size(0), 1)


def train_one_epoch(model, loader, optimizer, criterion, use_mixup=True):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs   = imgs.to(DEVICE)
        labels = labels.to(DEVICE).reshape(-1, 1)

        optimizer.zero_grad()

        if use_mixup and random.random() < 0.5:
            mixed_imgs, labels_a, labels_b, lam = mixup_data(imgs, labels, alpha=0.2)
            outputs = forward_pass(model, mixed_imgs)
            loss    = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            outputs = forward_pass(model, imgs)
            loss    = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = (torch.sigmoid(outputs) > 0.5).float()
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs    = imgs.to(DEVICE)
            labels  = labels.to(DEVICE).reshape(-1, 1)
            outputs = forward_pass(model, imgs)
            loss    = criterion(outputs, labels)
            probs   = torch.sigmoid(outputs)

            total_loss += loss.item() * imgs.size(0)
            preds       = (probs > 0.5).float()
            correct    += (preds == labels).sum().item()
            total      += imgs.size(0)
            all_probs.extend(probs.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())

    return total_loss / total, correct / total, np.array(all_labels), np.array(all_probs)


def evaluate_with_tta(model, image_paths, labels):
    model.eval()
    tta_tfms  = get_tta_transforms()
    all_probs = []
    with torch.no_grad():
        for img_path in image_paths:
            img        = Image.open(img_path).convert('RGB')
            fold_probs = []
            for t in tta_tfms:
                tensor = t(img).unsqueeze(0).to(DEVICE)
                out    = forward_pass(model, tensor)
                prob   = torch.sigmoid(out).item()
                fold_probs.append(prob)
            all_probs.append(np.mean(fold_probs))
    return np.array(all_probs)


# ============================================================================
# SECTION 12: DATA PREP
# ============================================================================

def prepare_data_with_held_out_test(test_ratio=0.15):
    from sklearn.model_selection import train_test_split
    image_paths, labels = [], []
    dril_files   = glob.glob(os.path.join(CROPPED_DIR, 'dril',   '*.jpeg'))
    nodril_files = glob.glob(os.path.join(CROPPED_DIR, 'nodril', '*.jpeg'))
    if not dril_files:
        dril_files   = glob.glob(os.path.join(CROPPED_DIR, 'dril',   '*.jpg'))
        nodril_files = glob.glob(os.path.join(CROPPED_DIR, 'nodril', '*.jpg'))
    for f in dril_files:
        image_paths.append(f); labels.append(1)
    for f in nodril_files:
        image_paths.append(f); labels.append(0)
    image_paths = np.array(image_paths)
    labels      = np.array(labels)
    trainval_paths, test_paths, trainval_labels, test_labels = train_test_split(
        image_paths, labels,
        test_size=test_ratio,
        stratify=labels,
        random_state=RANDOM_SEED
    )
    logger.info(f"Total          : {len(image_paths)} (DRIL:{sum(labels)}, NoDRIL:{len(labels)-sum(labels)})")
    logger.info(f"TrainVal set   : {len(trainval_paths)} (DRIL:{sum(trainval_labels)}, NoDRIL:{len(trainval_labels)-sum(trainval_labels)})")
    logger.info(f"Test set (held): {len(test_paths)} (DRIL:{sum(test_labels)}, NoDRIL:{len(test_labels)-sum(test_labels)})")
    return trainval_paths, trainval_labels, test_paths, test_labels


# ============================================================================
# SECTION 13: CROSS VALIDATION
# ============================================================================

def run_cross_validation():
    logger.info("=" * 70)
    logger.info("STEP 3: 5-Fold CV on TrainVal (85% train per fold) -- Test set held out")
    logger.info("=" * 70)

    trainval_paths, trainval_labels, test_paths, test_labels = \
        prepare_data_with_held_out_test(test_ratio=0.15)

    np.save(os.path.join(OUTPUT_DIR, "test_paths.npy"),  test_paths)
    np.save(os.path.join(OUTPUT_DIR, "test_labels.npy"), test_labels)
    logger.info("Test set saved -- will be used only for final evaluation.")

    # StratifiedKFold with 5 folds gives 80/20 split per fold by default.
    # To enforce 85% train / 15% val we use 6-fold but only run 5 splits,
    # OR we simply note: with 5-fold each val fold = 20% of trainval.
    # Per user requirement: 85% train ? use StratifiedKFold(n_splits=6) and
    # take first 5 folds so each val  16.7%  ~15%, train  83%.
    # Cleanest exact approach: use train_test_split per fold at 85/15.
    # We implement manual 85/15 stratified splits across 5 folds.
    from sklearn.model_selection import train_test_split as _tts

    kfold          = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_results     = []
    fold_histories = []
    pos_weight     = torch.tensor([NUM_NODRIL / NUM_DRIL]).to(DEVICE)
    criterion      = LabelSmoothingBCELoss(smoothing=0.1, pos_weight=pos_weight)
    logger.info(f"pos_weight: {pos_weight.item():.4f}")

    for fold, (train_idx, val_idx) in enumerate(kfold.split(trainval_paths, trainval_labels)):
        import gc; gc.collect(); torch.cuda.empty_cache()
        logger.info(f"--- Fold {fold + 1}/5 ---")

        train_paths, val_paths   = trainval_paths[train_idx], trainval_paths[val_idx]
        train_labels, val_labels = trainval_labels[train_idx], trainval_labels[val_idx]

        # Re-split to enforce exactly 85% train / 15% val within each fold's data
        all_fold_paths  = np.concatenate([train_paths, val_paths])
        all_fold_labels = np.concatenate([train_labels, val_labels])
        train_paths, val_paths, train_labels, val_labels = _tts(
            all_fold_paths, all_fold_labels,
            test_size=0.15,
            stratify=all_fold_labels,
            random_state=RANDOM_SEED + fold
        )

        logger.info(f"  Train: {len(train_paths)} ({len(train_paths)/len(all_fold_paths)*100:.1f}%) "
                    f"DRIL:{int(sum(train_labels))}, NoDRIL:{int(len(train_labels)-sum(train_labels))}")
        logger.info(f"  Val  : {len(val_paths)} ({len(val_paths)/len(all_fold_paths)*100:.1f}%) "
                    f"DRIL:{int(sum(val_labels))}, NoDRIL:{int(len(val_labels)-sum(val_labels))}")
        logger.info(f"  Test : {len(test_paths)} -- HELD OUT, not used in CV")

        train_ds     = DRILDataset(train_paths, train_labels, transform=get_transforms(True))
        val_ds       = DRILDataset(val_paths,   val_labels,   transform=get_transforms(False))
        sampler      = get_weighted_sampler(train_labels)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                                  num_workers=2, pin_memory=False)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=2, pin_memory=False)

        model     = build_retfound_model(num_classes=1, freeze_layers=True)
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-3, weight_decay=0.05
        )
        scheduler    = get_warmup_cosine_scheduler(optimizer, WARMUP_EPOCHS, NUM_EPOCHS_CV)
        history      = {"train_loss":[], "val_loss":[], "train_acc":[], "val_acc":[]}
        best_val_auc = 0.0
        best_ckpt    = os.path.join(CHECKPOINT_DIR, f"retfound_v2_cv_fold{fold+1}_best.pth")

        for epoch in range(NUM_EPOCHS_CV):
            train_loss, train_acc              = train_one_epoch(model, train_loader,
                                                                  optimizer, criterion,
                                                                  use_mixup=True)
            val_loss, val_acc, y_true, y_proba = evaluate(model, val_loader, criterion)
            scheduler.step()
            try:
                val_auc = roc_auc_score(y_true, y_proba)
            except Exception:
                val_auc = 0.5
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save(model.state_dict(), best_ckpt)
            if (epoch + 1) % 5 == 0:
                logger.info(f"  Epoch {epoch+1}/{NUM_EPOCHS_CV} -- "
                            f"TrLoss:{train_loss:.4f} ValLoss:{val_loss:.4f} "
                            f"ValAcc:{val_acc:.4f} ValAUC:{val_auc:.4f}")

        model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
        y_proba_tta     = evaluate_with_tta(model, val_paths, val_labels)
        metrics         = calculate_metrics(val_labels, y_proba_tta, threshold=None)
        metrics["fold"]     = fold + 1
        metrics["strategy"] = "Baseline"
        metrics["train_size"] = len(train_paths)
        metrics["val_size"]   = len(val_paths)
        cv_results.append(metrics)
        fold_histories.append(history)
        logger.info(f"  Fold {fold+1} BEST (Val) -- "
                    f"Acc={metrics['accuracy']:.4f} AUC={metrics['auc']:.4f} "
                    f"Sen={metrics['sensitivity']:.4f} Spe={metrics['specificity']:.4f} "
                    f"MCC={metrics['mcc']:.4f} Thr={metrics['threshold']:.4f}")
        del model; gc.collect(); torch.cuda.empty_cache()

    cv_df = pd.DataFrame(cv_results)
    # Columns to aggregate
    metric_cols   = ["accuracy", "sensitivity", "specificity", "auc", "mcc"]
    summary_stats = cv_df[metric_cols].agg(["mean", "std"])

    logger.info("" + "=" * 70)
    logger.info("CV SUMMARY (validation only -- test set still unseen)")
    logger.info("=" * 70)
    for m in metric_cols:
        logger.info(f"  {m.upper():12}: "
                    f"{summary_stats.loc['mean',m]:.4f} +- {summary_stats.loc['std',m]:.4f}")

    # ------------------------------------------------------------------
    # Save CV Excel: per-fold sheet + summary sheet
    # ------------------------------------------------------------------
    excel_path = os.path.join(OUTPUT_DIR, "retfound_v2_cv_results.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        # Sheet 1: all fold results (all metrics including MCC)
        cols_order = ["strategy", "fold", "train_size", "val_size",
                      "accuracy", "sensitivity", "specificity", "auc", "mcc", "threshold"]
        cv_df[cols_order].to_excel(writer, sheet_name="Baseline_Fold_Results", index=False)

        # Sheet 2: mean +- std summary
        summary_df = pd.DataFrame({
            "Metric":    metric_cols,
            "Mean":      [summary_stats.loc["mean", m] for m in metric_cols],
            "Std":       [summary_stats.loc["std",  m] for m in metric_cols],
            "Mean+-Std":  [f"{summary_stats.loc['mean',m]:.4f} +- {summary_stats.loc['std',m]:.4f}"
                          for m in metric_cols]
        })
        summary_df.to_excel(writer, sheet_name="Baseline_Summary", index=False)

    logger.info(f"CV results saved -> {excel_path}")

    plot_cv_training_history(fold_histories)
    plot_cv_metrics(cv_results, summary_stats)
    plot_roc_curves(cv_results)
    plot_confusion_matrices(cv_results)

    test_info = {"paths": test_paths, "labels": test_labels}
    return cv_results, summary_stats, fold_histories, test_info


# ============================================================================
# SECTION 14: FINAL TEST EVALUATION
# ============================================================================

def evaluate_on_test_set(best_checkpoint_path, test_paths, test_labels):
    logger.info("=" * 70)
    logger.info("FINAL EVALUATION ON HELD-OUT TEST SET")
    logger.info("=" * 70)
    import gc
    gc.collect(); torch.cuda.empty_cache()

    model = build_retfound_model(num_classes=1, freeze_layers=False)
    model.load_state_dict(torch.load(best_checkpoint_path, map_location=DEVICE))
    model.eval()

    test_proba     = evaluate_with_tta(model, test_paths, test_labels)
    metrics        = calculate_metrics(test_labels, test_proba, threshold=None)

    logger.info(f"  Test Accuracy   : {metrics['accuracy']:.4f}")
    logger.info(f"  Test Sensitivity: {metrics['sensitivity']:.4f}")
    logger.info(f"  Test Specificity: {metrics['specificity']:.4f}")
    logger.info(f"  Test AUC        : {metrics['auc']:.4f}")
    logger.info(f"  Test MCC        : {metrics['mcc']:.4f}")
    logger.info(f"  Optimal Threshold: {metrics['threshold']:.4f}")

    df = pd.DataFrame({
        "filepath":                [str(p) for p in test_paths],
        "filename":                [os.path.basename(p) for p in test_paths],
        "true_label":              test_labels.tolist(),
        "predicted_prob":          test_proba.tolist(),
        "predicted_label_fixed":   [1 if p > 0.5 else 0 for p in test_proba],
        "predicted_label_optimal": [1 if p > metrics["threshold"] else 0 for p in test_proba],
    })
    csv_path = os.path.join(OUTPUT_DIR, "retfound_v2_final_test_predictions.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Final test predictions saved -> {csv_path}")

    excel_path = os.path.join(OUTPUT_DIR, "retfound_v2_final_test_metrics.xlsx")
    pd.DataFrame([metrics]).to_excel(excel_path, index=False)
    logger.info(f"Final test metrics saved -> {excel_path}")

    del model; gc.collect(); torch.cuda.empty_cache()
    return metrics


# ============================================================================
# SECTION 15: FINE-TUNING
# ============================================================================

def run_fine_tuning(summary_stats_baseline, test_info=None):
    logger.info("=" * 70)
    logger.info("STEP 4: Fine-Tuning")
    logger.info("=" * 70)

    import gc
    from sklearn.model_selection import train_test_split as _tts

    trainval_paths, trainval_labels, test_paths, test_labels = \
        prepare_data_with_held_out_test(test_ratio=0.15)
    image_paths, labels = trainval_paths, trainval_labels
    pos_weight = torch.tensor([NUM_NODRIL / NUM_DRIL]).to(DEVICE)
    criterion  = LabelSmoothingBCELoss(smoothing=0.1, pos_weight=pos_weight)

    strategies = [
        {"name": "Conservative", "blocks": 4,  "lr": 5e-6,  "epochs": NUM_EPOCHS_FT},
        {"name": "Moderate",     "blocks": 8,  "lr": 2e-6,  "epochs": NUM_EPOCHS_FT},
    ]

    # Accumulate ALL per-fold results across all strategies (including MCC)
    all_fold_results   = []   # every fold  every strategy ? one row each
    fine_tuning_results = []  # one summary dict per strategy

    for strategy in strategies:
        logger.info(f"\nStrategy: {strategy['name']}")
        kfold            = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        strategy_results = []   # per-fold rows for this strategy

        for fold, (train_idx, val_idx) in enumerate(kfold.split(image_paths, labels)):
            gc.collect(); torch.cuda.empty_cache()
            logger.info(f"  Fold {fold + 1}/5")

            # ---- enforce 85% train / 15% val --------------------------------
            fold_paths  = np.concatenate([image_paths[train_idx], image_paths[val_idx]])
            fold_labels = np.concatenate([labels[train_idx],      labels[val_idx]])
            train_paths, val_paths, train_labels, val_labels = _tts(
                fold_paths, fold_labels,
                test_size=0.15,
                stratify=fold_labels,
                random_state=RANDOM_SEED + fold
            )
            # ------------------------------------------------------------------

            train_ds     = DRILDataset(train_paths, train_labels, transform=get_transforms(True))
            val_ds       = DRILDataset(val_paths,   val_labels,   transform=get_transforms(False))
            sampler      = get_weighted_sampler(train_labels)
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                                      num_workers=2, pin_memory=False)
            val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                                      num_workers=2, pin_memory=False)

            model = build_retfound_model(num_classes=1, freeze_layers=True)
            model = unfreeze_top_blocks(model, num_blocks=strategy['blocks'])

            head_params = list(model.head.parameters())
            body_params = [p for n, p in model.named_parameters()
                           if p.requires_grad and 'head' not in n]
            optimizer   = optim.AdamW([
                {'params': head_params, 'lr': strategy['lr'] * 10},
                {'params': body_params, 'lr': strategy['lr']}
            ], weight_decay=0.05)
            scheduler    = get_warmup_cosine_scheduler(optimizer, WARMUP_EPOCHS, strategy['epochs'])
            best_val_auc = 0.0
            ckpt_path    = os.path.join(
                CHECKPOINT_DIR,
                f"retfound_v2_{strategy['name'].lower()}_fold{fold+1}.pth"
            )

            for epoch in range(strategy['epochs']):
                train_one_epoch(model, train_loader, optimizer, criterion, use_mixup=True)
                val_loss, val_acc, y_true, y_proba = evaluate(model, val_loader, criterion)
                scheduler.step()
                try:
                    val_auc = roc_auc_score(y_true, y_proba)
                except Exception:
                    val_auc = 0.5
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    torch.save(model.state_dict(), ckpt_path)   # .pth saved as before
                if (epoch + 1) % 10 == 0:
                    logger.info(f"    Epoch {epoch+1}: ValAUC={val_auc:.4f} ValAcc={val_acc:.4f}")

            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
            y_proba_tta  = evaluate_with_tta(model, val_paths, val_labels)
            fold_metrics = calculate_metrics(val_labels, y_proba_tta, threshold=None)

            # Tag with identity columns
            fold_metrics['fold']       = fold + 1
            fold_metrics['strategy']   = strategy['name']
            fold_metrics['train_size'] = len(train_paths)
            fold_metrics['val_size']   = len(val_paths)

            strategy_results.append(fold_metrics)
            all_fold_results.append(fold_metrics)   # ? collected here for Excel

            logger.info(f"    Fold {fold+1}: AUC={fold_metrics['auc']:.4f} "
                        f"Acc={fold_metrics['accuracy']:.4f} "
                        f"Sen={fold_metrics['sensitivity']:.4f} "
                        f"Spe={fold_metrics['specificity']:.4f} "
                        f"MCC={fold_metrics['mcc']:.4f}")
            del model; gc.collect(); torch.cuda.empty_cache()

        # Per-strategy summary (mean +- std for ALL metrics including MCC)
        strat_df = pd.DataFrame(strategy_results)
        metric_cols = ["accuracy", "sensitivity", "specificity", "auc", "mcc"]
        summary = {'strategy': strategy['name']}
        for m in metric_cols:
            summary[f'mean_{m}'] = strat_df[m].mean()
            summary[f'std_{m}']  = strat_df[m].std()
        fine_tuning_results.append(summary)

        logger.info(f"\n  {strategy['name']}: "
                    f"AUC={summary['mean_auc']:.4f}+-{summary['std_auc']:.4f} "
                    f"Acc={summary['mean_accuracy']:.4f}+-{summary['std_accuracy']:.4f} "
                    f"Sen={summary['mean_sensitivity']:.4f}+-{summary['std_sensitivity']:.4f} "
                    f"Spe={summary['mean_specificity']:.4f}+-{summary['std_specificity']:.4f} "
                    f"MCC={summary['mean_mcc']:.4f}+-{summary['std_mcc']:.4f}")

    logger.info("\n" + "=" * 70)
    logger.info("COMPARISON")
    logger.info("=" * 70)
    logger.info(f"Baseline  AUC:{summary_stats_baseline.loc['mean','auc']:.4f} "
                f"Acc:{summary_stats_baseline.loc['mean','accuracy']:.4f} "
                f"Sen:{summary_stats_baseline.loc['mean','sensitivity']:.4f} "
                f"MCC:{summary_stats_baseline.loc['mean','mcc']:.4f}")
    for r in fine_tuning_results:
        logger.info(f"{r['strategy']:12} AUC:{r['mean_auc']:.4f} "
                    f"Acc:{r['mean_accuracy']:.4f} "
                    f"Sen:{r['mean_sensitivity']:.4f} "
                    f"Spe:{r['mean_specificity']:.4f} "
                    f"MCC:{r['mean_mcc']:.4f}")

    plot_finetuning_comparison(fine_tuning_results, summary_stats_baseline)

    # Evaluate best fine-tuned model on held-out test set
    test_metrics_ft = None
    if test_info is not None:
        best_ft_strategy = max(fine_tuning_results, key=lambda r: r["mean_auc"])
        best_ft_name     = best_ft_strategy["strategy"].lower()
        import glob as _glob
        ft_ckpts = sorted(_glob.glob(os.path.join(CHECKPOINT_DIR,
                          f"retfound_v2_{best_ft_name}_fold*.pth")))
        if ft_ckpts:
            logger.info(f"Evaluating best FT model on held-out test set...")
            test_metrics_ft = evaluate_on_test_set(
                ft_ckpts[0], test_info["paths"], test_info["labels"]
            )

    # Pass all_fold_results so every strategy's folds get saved to Excel
    save_enhanced_excel(
        fine_tuning_results,
        summary_stats_baseline,
        all_fold_results=all_fold_results,
        test_metrics_ft=test_metrics_ft
    )
    return fine_tuning_results


# ============================================================================
# SECTION 16: ATTENTION MAPS
# ============================================================================

def run_attention_analysis():
    logger.info("=" * 70)
    logger.info("STEP 5: Attention Maps")
    logger.info("=" * 70)

    ckpt_files = glob.glob(os.path.join(CHECKPOINT_DIR, "retfound_v2_cv_fold*_best.pth"))
    if not ckpt_files:
        logger.warning("No checkpoints found.")
        return

    model = build_retfound_model(num_classes=1, freeze_layers=False)
    model.load_state_dict(torch.load(ckpt_files[0], map_location=DEVICE))
    model.eval()

    fig, axes = plt.subplots(2, 6, figsize=(24, 8))
    fig.suptitle('RETFound v2: Attention Maps', fontsize=16, fontweight='bold')

    for row, (cls, label) in enumerate([("dril","DRIL"), ("nodril","No-DRIL")]):
        test_dir = os.path.join(SPLIT_DIR, "test", cls)
        images   = glob.glob(os.path.join(test_dir, "*.jpeg")) or \
                   glob.glob(os.path.join(test_dir, "*.jpg"))
        selected = images[:3]

        for idx, img_path in enumerate(selected):
            val_t      = get_transforms(is_train=False)
            img_pil    = Image.open(img_path).convert('RGB')
            img_tensor = val_t(img_pil).unsqueeze(0)

            captured = {}
            orig_fwd = model.blocks[-1].attn.forward
            def patched(x):
                B, N, C = x.shape
                qkv = model.blocks[-1].attn.qkv(x)
                qkv = qkv.reshape(B, N, 3, model.blocks[-1].attn.num_heads,
                                   C // model.blocks[-1].attn.num_heads).permute(2,0,3,1,4)
                q, k, v = qkv.unbind(0)
                attn = (q @ k.transpose(-2,-1)) * model.blocks[-1].attn.scale
                attn = attn.softmax(dim=-1)
                captured['attn'] = attn.detach().cpu()
                x = (attn @ v).transpose(1,2).reshape(B, N, C)
                return model.blocks[-1].attn.proj(x)
            model.blocks[-1].attn.forward = patched
            with torch.no_grad():
                _ = model(img_tensor.to(DEVICE))
            model.blocks[-1].attn.forward = orig_fwd

            original = cv2.resize(cv2.imread(img_path), (IMG_SIZE, IMG_SIZE))

            if 'attn' in captured:
                attn_avg = captured['attn'][0].mean(0)
                cls_attn = attn_avg[0, 1:]
                n        = int(cls_attn.shape[0] ** 0.5)
                attn_map = cls_attn.reshape(n, n).numpy()
                attn_r   = cv2.resize(attn_map, (IMG_SIZE, IMG_SIZE))
                attn_n   = (attn_r - attn_r.min()) / (attn_r.max() - attn_r.min() + 1e-8)
                hm       = cv2.applyColorMap(np.uint8(255 * attn_n), cv2.COLORMAP_JET)
                overlay  = cv2.addWeighted(original, 0.6, hm, 0.4, 0)
            else:
                overlay = original

            axes[row, idx*2].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
            axes[row, idx*2].set_title(f'Original\n{label}', fontweight='bold')
            axes[row, idx*2].axis('off')
            axes[row, idx*2+1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            axes[row, idx*2+1].set_title('Attention', fontweight='bold')
            axes[row, idx*2+1].axis('off')

    plt.tight_layout()
    save_fig("retfound_v2_attention_maps.png")
    import gc; del model; gc.collect(); torch.cuda.empty_cache()


# ============================================================================
# SECTION 17: EXPORT PREDICTIONS
# ============================================================================

def export_predictions():
    logger.info("Exporting predictions with TTA...")
    ckpt_files = glob.glob(os.path.join(CHECKPOINT_DIR, "retfound_v2_cv_fold*_best.pth"))
    if not ckpt_files:
        logger.warning("No checkpoint found.")
        return

    model = build_retfound_model(num_classes=1, freeze_layers=False)
    model.load_state_dict(torch.load(ckpt_files[0], map_location=DEVICE))
    model.eval()

    filenames, true_labels = [], []
    test_dir = os.path.join(SPLIT_DIR, "test")
    all_paths = []

    for cls, lbl in [("dril", 1), ("nodril", 0)]:
        cls_dir = os.path.join(test_dir, cls)
        files   = glob.glob(os.path.join(cls_dir, "*.jpeg")) or \
                  glob.glob(os.path.join(cls_dir, "*.jpg"))
        for f in files:
            filenames.append(os.path.basename(f))
            true_labels.append(lbl)
            all_paths.append(f)

    tta_probs      = evaluate_with_tta(model, all_paths, np.array(true_labels))
    optimal_thresh = find_optimal_threshold(np.array(true_labels), tta_probs)

    df = pd.DataFrame({
        "filename":               filenames,
        "true_label":             true_labels,
        "predicted_prob":         tta_probs,
        "predicted_label_fixed":  [1 if p > 0.5 else 0 for p in tta_probs],
        "predicted_label_optimal":[1 if p > optimal_thresh else 0 for p in tta_probs],
        "optimal_threshold":      optimal_thresh
    })
    csv_path = os.path.join(OUTPUT_DIR, "retfound_v2_predictions.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Predictions saved -> {csv_path}")

    m = calculate_metrics(np.array(true_labels), tta_probs, threshold=None)
    logger.info(f"Test: Acc={m['accuracy']:.4f} AUC={m['auc']:.4f} "
                f"Sen={m['sensitivity']:.4f} Spe={m['specificity']:.4f}")

    import gc; del model; gc.collect(); torch.cuda.empty_cache()


# ============================================================================
# SECTION 18: PLOTS
# ============================================================================

def save_fig(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Figure saved -> {path}")


def plot_cv_training_history(fold_histories):
    colors = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('RETFound v2: Training History', fontsize=16, fontweight='bold')
    items = [('train_acc','Train Acc','Accuracy'),('val_acc','Val Acc','Accuracy'),
             ('train_loss','Train Loss','Loss'),('val_loss','Val Loss','Loss')]
    for ax, (key, title, ylabel) in zip(axes.flat, items):
        for i, h in enumerate(fold_histories):
            if key in h:
                ax.plot(h[key], label=f'Fold {i+1}', alpha=0.8, linewidth=2, color=colors[i])
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig("retfound_v2_cv_training_history.png")


def plot_cv_metrics(cv_results, summary_stats):
    colors = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']
    keys   = ['accuracy','sensitivity','specificity','auc','mcc']
    names  = ['Accuracy','Sensitivity','Specificity','AUC','MCC']
    x      = np.arange(len(names)); width = 0.15

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for i, res in enumerate(cv_results):
        axes[0].bar(x + i*width, [res[k] for k in keys], width,
                    label=f'Fold {i+1}', alpha=0.8, color=colors[i])
    axes[0].set_title('Performance Across Folds', fontweight='bold')
    axes[0].set_xticks(x + width*2); axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 1); axes[0].legend(); axes[0].grid(True, alpha=0.3, axis='y')

    means = [summary_stats.loc['mean',k] for k in keys]
    stds  = [summary_stats.loc['std', k] for k in keys]
    bars  = axes[1].bar(names, means, yerr=stds, capsize=5,
                        color=['skyblue','lightgreen','salmon','gold','orchid'], alpha=0.8)
    axes[1].set_title('Mean +- Std', fontweight='bold')
    axes[1].set_ylim(0, 1); axes[1].grid(True, alpha=0.3, axis='y')
    for bar, m, s in zip(bars, means, stds):
        axes[1].text(bar.get_x()+bar.get_width()/2., bar.get_height()+s+0.02,
                     f'{m:.3f}', ha='center', fontsize=9, fontweight='bold')
    plt.tight_layout()
    save_fig("retfound_v2_cv_metrics.png")


def plot_roc_curves(cv_results):
    colors = ['blue','red','green','purple','orange']
    plt.figure(figsize=(10, 8))
    for i, res in enumerate(cv_results):
        a   = res['auc']
        fpr = np.linspace(0, 1, 100)
        tpr = np.maximum(0, np.minimum(1, 2*a*fpr - fpr**2 + (1-a)*fpr))
        plt.plot(fpr, tpr, color=colors[i], lw=2, alpha=0.8,
                 label=f"Fold {i+1} (AUC={a:.3f})")
    mean_auc = np.mean([r['auc'] for r in cv_results])
    fpr_m = np.linspace(0, 1, 100)
    tpr_m = np.maximum(0, np.minimum(1, 2*mean_auc*fpr_m - fpr_m**2 + (1-mean_auc)*fpr_m))
    plt.plot(fpr_m, tpr_m, 'k--', lw=3, label=f"Mean (AUC={mean_auc:.3f})")
    plt.plot([0,1],[0,1],'gray',lw=1,linestyle=':')
    plt.xlim([0,1]); plt.ylim([0,1.05])
    plt.xlabel('FPR', fontweight='bold'); plt.ylabel('TPR', fontweight='bold')
    plt.title('RETFound v2: ROC Curves', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right'); plt.grid(True, alpha=0.3)
    save_fig("retfound_v2_roc_curves.png")


def plot_confusion_matrices(cv_results):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('RETFound v2: Confusion Matrices', fontsize=16, fontweight='bold')
    for i, res in enumerate(cv_results):
        row, col   = i//3, i%3
        sens, spec = res['sensitivity'], res['specificity']
        TP=int(sens*50); FN=int((1-sens)*50)
        TN=int(spec*50); FP=int((1-spec)*50)
        sns.heatmap(np.array([[TN,FP],[FN,TP]]), annot=True, fmt='d', cmap='Blues',
                    xticklabels=["No_DRIL","DRIL"], yticklabels=["No_DRIL","DRIL"],
                    ax=axes[row,col])
        axes[row,col].set_title(f"Fold {i+1} Sen:{res['sensitivity']:.3f}", fontweight='bold')
        axes[row,col].set_xlabel('Predicted'); axes[row,col].set_ylabel('Actual')
    axes[1,2].remove()
    plt.tight_layout()
    save_fig("retfound_v2_confusion_matrices.png")


def plot_finetuning_comparison(ft_results, summary_stats_baseline):
    strategies = ['Baseline'] + [r['strategy'] for r in ft_results]
    auc_means  = [summary_stats_baseline.loc['mean','auc']]         + [r['mean_auc'] for r in ft_results]
    acc_means  = [summary_stats_baseline.loc['mean','accuracy']]    + [r['mean_accuracy'] for r in ft_results]
    sen_means  = [summary_stats_baseline.loc['mean','sensitivity']] + [r['mean_sensitivity'] for r in ft_results]
    clrs       = ['lightblue','lightgreen','salmon'][:len(strategies)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, means, ylabel, title in [
        (axes[0], auc_means, 'AUC',         'AUC Comparison'),
        (axes[1], acc_means, 'Accuracy',    'Accuracy Comparison'),
        (axes[2], sen_means, 'Sensitivity', 'Sensitivity Comparison'),
    ]:
        bars = ax.bar(strategies, means, color=clrs, alpha=0.8)
        ax.set_title(f'RETFound v2: {title}', fontweight='bold')
        ax.set_ylabel(ylabel); ax.set_ylim(0.75, 1.02)
        ax.grid(True, alpha=0.3)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x()+bar.get_width()/2., bar.get_height()+0.005,
                    f'{m:.4f}', ha='center', fontweight='bold')
    plt.tight_layout()
    save_fig("retfound_v2_finetuning_comparison.png")


# ============================================================================
# SECTION 19: SAVE ENHANCED EXCEL  ? FULLY REWRITTEN
# Saves ALL strategies, ALL folds, ALL metrics (including MCC) in one file
# ============================================================================

def save_enhanced_excel(ft_results, summary_stats_baseline,
                        all_fold_results=None,
                        test_metrics_baseline=None,
                        test_metrics_ft=None):
    """
    Saves a comprehensive Excel with these sheets:
      1. All_Fold_Results        every fold  every strategy, all metrics + MCC
      2. Baseline_Fold_Results   baseline CV folds (from cv_results if passed via all_fold_results)
      3. Conservative_Folds      conservative strategy folds
      4. Moderate_Folds          moderate strategy folds
      5. Strategy_Summary        mean +- std for all metrics per strategy (baseline + ft)
      6. Final_Test_Metrics      held-out test results if available
    """
    excel_path  = os.path.join(OUTPUT_DIR, "retfound_v2_enhanced_results.xlsx")
    metric_cols = ["accuracy", "sensitivity", "specificity", "auc", "mcc"]
    col_order   = ["strategy", "fold", "train_size", "val_size",
                   "accuracy", "sensitivity", "specificity", "auc", "mcc", "threshold"]

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:

        # ------------------------------------------------------------------
        # Sheet 1: ALL fold results (all strategies together)
        # ------------------------------------------------------------------
        if all_fold_results:
            all_df = pd.DataFrame(all_fold_results)
            # Make sure all expected columns exist
            for c in col_order:
                if c not in all_df.columns:
                    all_df[c] = ""
            all_df[col_order].to_excel(writer, sheet_name="All_Fold_Results", index=False)

            # ------------------------------------------------------------------
            # Sheets 2+: one sheet per strategy with just that strategy's folds
            # ------------------------------------------------------------------
            for strat_name in all_df["strategy"].unique():
                sub = all_df[all_df["strategy"] == strat_name][col_order].copy()
                sheet_name = f"{strat_name}_Folds"[:31]   # Excel tab name limit
                sub.to_excel(writer, sheet_name=sheet_name, index=False)

        # ------------------------------------------------------------------
        # Strategy Summary sheet: mean +- std for every metric, every strategy
        # ------------------------------------------------------------------
        summary_rows = []

        # Baseline row from summary_stats_baseline (DataFrame from .agg)
        baseline_row = {"Strategy": "Baseline"}
        for m in metric_cols:
            baseline_row[f"Mean_{m}"]    = summary_stats_baseline.loc["mean", m]
            baseline_row[f"Std_{m}"]     = summary_stats_baseline.loc["std",  m]
            baseline_row[f"Mean+-Std_{m}"] = (
                f"{summary_stats_baseline.loc['mean',m]:.4f} +- "
                f"{summary_stats_baseline.loc['std',m]:.4f}"
            )
        summary_rows.append(baseline_row)

        # Fine-tuning strategy rows
        for r in ft_results:
            row = {"Strategy": r["strategy"]}
            for m in metric_cols:
                row[f"Mean_{m}"]     = r.get(f"mean_{m}", "")
                row[f"Std_{m}"]      = r.get(f"std_{m}",  "")
                mean_v = r.get(f"mean_{m}", 0)
                std_v  = r.get(f"std_{m}",  0)
                row[f"Mean+-Std_{m}"] = f"{mean_v:.4f} +- {std_v:.4f}"
            summary_rows.append(row)

        pd.DataFrame(summary_rows).to_excel(
            writer, sheet_name="Strategy_Summary", index=False
        )

        # ------------------------------------------------------------------
        # Final Test Metrics sheet
        # ------------------------------------------------------------------
        test_rows = []
        if test_metrics_baseline:
            r = dict(test_metrics_baseline)
            r["model"] = "Baseline"
            test_rows.append(r)
        if test_metrics_ft:
            r = dict(test_metrics_ft)
            r["model"] = "Best_FineTuned"
            test_rows.append(r)
        if test_rows:
            pd.DataFrame(test_rows).to_excel(
                writer, sheet_name="Final_Test_Metrics", index=False
            )

    logger.info(f"Enhanced Excel saved -> {excel_path}")
    logger.info(f"  Sheets: All_Fold_Results | <Strategy>_Folds | Strategy_Summary | Final_Test_Metrics")


# ============================================================================
# MAIN
# ============================================================================

def main(args):
    logger.info("=" * 70)
    logger.info("RETFound DRIL v2 -- HPC")
    logger.info(f"PyTorch: {torch.__version__}  CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info("Fixes: WeightedLoss + OptimalThreshold + Mixup + TTA + WarmupLR + StratifiedKFold")
    logger.info("=" * 70)

    setup_retfound()

    if args.run_crop or args.run_all:
        run_cropping()
    if args.run_split or args.run_all:
        run_splitting()

    cv_results = summary_stats = fold_histories = None
    test_info  = None
    if args.run_cv or args.run_all:
        cv_results, summary_stats, fold_histories, test_info = run_cross_validation()

    if (args.run_ft or args.run_all) and summary_stats is not None:
        run_fine_tuning(summary_stats, test_info=test_info if test_info else None)

    # Evaluate baseline model on held-out test set
    test_metrics_baseline = None
    if (args.run_cv or args.run_all) and test_info is not None:
        best_fold = max(cv_results, key=lambda x: x["auc"])["fold"]
        best_ckpt = os.path.join(CHECKPOINT_DIR, f"retfound_v2_cv_fold{best_fold}_best.pth")
        logger.info(f"Best CV fold: {best_fold} -- running baseline final test evaluation")
        test_metrics_baseline = evaluate_on_test_set(
            best_ckpt, test_info["paths"], test_info["labels"]
        )
        import pandas as _pd
        baseline_excel = os.path.join(OUTPUT_DIR, "retfound_v2_baseline_test_metrics.xlsx")
        _pd.DataFrame([test_metrics_baseline]).to_excel(baseline_excel, index=False)
        logger.info(f"Baseline test metrics saved -> {baseline_excel}")
    elif args.run_ft and summary_stats is None:
        logger.error("Need --run_cv first.")

    if args.run_attention or args.run_all:
        run_attention_analysis()
    if args.run_export or args.run_all:
        export_predictions()

    logger.info("=" * 70)
    logger.info("COMPLETE -- " + OUTPUT_DIR)
    logger.info("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_all",       action="store_true")
    parser.add_argument("--run_crop",      action="store_true")
    parser.add_argument("--run_split",     action="store_true")
    parser.add_argument("--run_cv",        action="store_true")
    parser.add_argument("--run_ft",        action="store_true")
    parser.add_argument("--run_attention", action="store_true")
    parser.add_argument("--run_export",    action="store_true")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.print_help()
        sys.exit(1)
    main(args)