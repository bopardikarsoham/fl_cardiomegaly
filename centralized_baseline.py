"""
baseline.py — Centralized training for ResNet-18, DenseNet-121, AlexNet.

No Optuna — well-chosen fixed hyperparams per model.
75 epochs max, early stopping patience=10 on val F1.

Usage:
  python baseline.py                   # all 3 models
  python baseline.py --model resnet18  # single model
"""

import os, json, time, argparse, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.models import (
    resnet18,    ResNet18_Weights,
    densenet121, DenseNet121_Weights,
    alexnet,     AlexNet_Weights,
)
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.metrics import (
    f1_score, roc_auc_score, accuracy_score,
    precision_score, recall_score,
    confusion_matrix, roc_curve,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ──────────────────────────────────────────
# CONFIG — update paths
# ──────────────────────────────────────────
DATASET_ROOT = ""   # ← change this
CSV_DIR      = "csvs/"                   # ← change this (folder containing the 4 CSVs)
RESULTS_DIR  = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

FULL_EPOCHS  = 75
ES_PATIENCE  = 10    # early stopping patience on val F1
NUM_CLASSES  = 2

# ──────────────────────────────────────────
# Per-model hyperparams
# Tuned based on dataset size (~1700 images),
# transfer learning best practices for medical imaging
# ──────────────────────────────────────────
MODEL_CONFIGS = {
    "resnet18": {
        "lr":             2e-4,
        "weight_decay":   1e-4,
        "batch_size":     32,
        "unfreeze_depth": 2,     # layer4 + fc
        "dropout_p":      0.3,
        "label_smoothing":0.05,
        "grad_clip":      1.0,
        "optimizer":      "adamw",
        "scheduler":      "cosine_restarts",
    },
    "densenet121": {
        "lr":             1e-4,
        "weight_decay":   1e-4,
        "batch_size":     16,    # DenseNet is memory hungry
        "unfreeze_depth": 2,     # denseblock4 + fc
        "dropout_p":      0.3,
        "label_smoothing":0.05,
        "grad_clip":      1.0,
        "optimizer":      "adamw",
        "scheduler":      "cosine_restarts",
    },
    "alexnet": {
        "lr":             5e-4,
        "weight_decay":   5e-4,
        "batch_size":     32,
        "unfreeze_depth": 2,     # classifier[4:] + head
        "dropout_p":      0.4,   # AlexNet already has dropout, stack more
        "label_smoothing":0.05,
        "grad_clip":      2.0,
        "optimizer":      "adamw",
        "scheduler":      "cosine",
    },
}

# ──────────────────────────────────────────
# Device
# ──────────────────────────────────────────
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)
print(f"Device : {device}\n")

# ──────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────
class CheXpertDataset(Dataset):
    def __init__(self, csv_paths, dataset_root, transform=None):
        dfs = []
        for path, label in csv_paths:
            df = pd.read_csv(path)
            df["label"] = label
            dfs.append(df)
        self.df           = pd.concat(dfs, ignore_index=True).reset_index(drop=True)
        self.dataset_root = dataset_root
        self.transform    = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = os.path.join(self.dataset_root, row["Path"])
        label    = int(row["label"])
        img      = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def make_loaders(batch_size):
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])
    train_ds = CheXpertDataset(
        [(os.path.join(CSV_DIR, "train_cardiomegaly.csv"), 1),
         (os.path.join(CSV_DIR, "train_control.csv"),      0)],
        DATASET_ROOT, train_tf,
    )
    val_ds = CheXpertDataset(
        [(os.path.join(CSV_DIR, "val_cardiomegaly.csv"), 1),
         (os.path.join(CSV_DIR, "val_control.csv"),      0)],
        DATASET_ROOT, val_tf,
    )
    print(f"  Train : {len(train_ds)} images  |  Val : {len(val_ds)} images")
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0),
            DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0))


# ──────────────────────────────────────────
# Model builders
# ──────────────────────────────────────────
def build_resnet18(unfreeze_depth, dropout_p):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_depth >= 2:
        for p in model.layer4.parameters():
            p.requires_grad = True
    if unfreeze_depth >= 3:
        for p in model.layer3.parameters():
            p.requires_grad = True
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(512, NUM_CLASSES),
    )
    return model


def build_densenet121(unfreeze_depth, dropout_p):
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_depth >= 2:
        for p in model.features.denseblock4.parameters():
            p.requires_grad = True
        for p in model.features.transition3.parameters():
            p.requires_grad = True
    if unfreeze_depth >= 3:
        for p in model.features.denseblock3.parameters():
            p.requires_grad = True
        for p in model.features.transition2.parameters():
            p.requires_grad = True
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(1024, NUM_CLASSES),
    )
    return model


def build_alexnet(unfreeze_depth, dropout_p):
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_depth >= 2:
        for p in model.classifier[4:].parameters():
            p.requires_grad = True
    if unfreeze_depth >= 3:
        for p in model.classifier[1:].parameters():
            p.requires_grad = True
        for p in model.features[8:].parameters():
            p.requires_grad = True
    model.classifier[6] = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(4096, NUM_CLASSES),
    )
    return model


BUILDERS = {
    "resnet18":    build_resnet18,
    "densenet121": build_densenet121,
    "alexnet":     build_alexnet,
}

# ──────────────────────────────────────────
# Evaluate
# ──────────────────────────────────────────
def evaluate(model, loader):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            out   = model(images)
            probs = torch.softmax(out, dim=1)[:, 1]
            preds = torch.argmax(out, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    y, yh, yp  = np.array(all_labels), np.array(all_preds), np.array(all_probs)
    fpr, tpr, _ = roc_curve(y, yp)
    return {
        "accuracy":  float(accuracy_score(y, yh)),
        "f1":        float(f1_score(y, yh, average="macro", zero_division=0)),
        "auc":       float(roc_auc_score(y, yp)),
        "precision": float(precision_score(y, yh, average="macro", zero_division=0)),
        "recall":    float(recall_score(y, yh,    average="macro", zero_division=0)),
        "cm":        confusion_matrix(y, yh).tolist(),
        "fpr":       fpr.tolist(),
        "tpr":       tpr.tolist(),
    }


# ──────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────
def train_model(model_name, cfg):
    print(f"\n{'='*55}")
    print(f"  {model_name.upper()}")
    print(f"  lr={cfg['lr']}  wd={cfg['weight_decay']}  "
          f"bs={cfg['batch_size']}  unfreeze={cfg['unfreeze_depth']}  "
          f"opt={cfg['optimizer']}  sched={cfg['scheduler']}")
    print(f"{'='*55}")

    train_loader, val_loader = make_loaders(cfg["batch_size"])

    model     = BUILDERS[model_name](cfg["unfreeze_depth"], cfg["dropout_p"]).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable:,} / {total:,}  "
          f"({100*trainable/total:.1f}%)\n")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    if cfg["optimizer"] == "adamw":
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
    elif cfg["optimizer"] == "adam":
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
    else:
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg["lr"], weight_decay=cfg["weight_decay"],
            momentum=0.9, nesterov=True
        )

    if cfg["scheduler"] == "cosine_restarts":
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=max(FULL_EPOCHS // 3, 1), T_mult=2
        )
    elif cfg["scheduler"] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=FULL_EPOCHS
        )
    elif cfg["scheduler"] == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=max(FULL_EPOCHS // 3, 1), gamma=0.3
        )

    best_f1    = 0.0
    best_wts   = None
    no_improve = 0
    log        = []
    t0         = time.time()

    for epoch in range(1, FULL_EPOCHS + 1):

        # Train
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        # Evaluate
        m          = evaluate(model, val_loader)
        m["epoch"] = epoch
        m["loss"]  = total_loss / len(train_loader)
        m["lr"]    = optimizer.param_groups[0]["lr"]
        log.append(m)

        # Early stopping
        if m["f1"] > best_f1:
            best_f1    = m["f1"]
            best_wts   = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
            flag       = " ← best"
        else:
            no_improve += 1
            flag       = f" (no improve {no_improve}/{ES_PATIENCE})"

        print(f"  Epoch {epoch:02d}/{FULL_EPOCHS}  "
              f"Loss {m['loss']:.4f}  "
              f"Acc {m['accuracy']*100:.2f}%  "
              f"F1 {m['f1']:.4f}  "
              f"AUC {m['auc']:.4f}  "
              f"LR {m['lr']:.2e}"
              f"{flag}")

        if no_improve >= ES_PATIENCE:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    # Restore best weights
    model.load_state_dict(best_wts)
    best_row = max(log, key=lambda r: r["f1"])

    elapsed = time.time() - t0
    print(f"\n  Best → Epoch {best_row['epoch']}  "
          f"F1 {best_f1:.4f}  "
          f"Acc {best_row['accuracy']*100:.2f}%  "
          f"AUC {best_row['auc']:.4f}  "
          f"({elapsed/60:.1f} min)")

    # Save weights
    torch.save(model.state_dict(),
               os.path.join(RESULTS_DIR, f"best_{model_name}.pth"))

    # Save epoch log (strip large arrays for CSV)
    csv_rows = [{k: v for k, v in r.items() if k not in ("fpr", "tpr", "cm")}
                for r in log]
    pd.DataFrame(csv_rows).to_csv(
        os.path.join(RESULTS_DIR, f"baseline_{model_name}_epochs.csv"), index=False
    )

    # Save full metrics of best epoch
    with open(os.path.join(RESULTS_DIR,
              f"baseline_{model_name}_metrics.json"), "w") as f:
        json.dump(best_row, f, indent=2)

    return best_row


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all",
                        choices=["all", "resnet18", "densenet121", "alexnet"])
    args = parser.parse_args()

    models_to_run = (["resnet18", "densenet121", "alexnet"]
                     if args.model == "all" else [args.model])

    summary = {}
    t_total = time.time()

    for model_name in models_to_run:
        summary[model_name] = train_model(model_name, MODEL_CONFIGS[model_name])

    # Summary table
    print(f"\n{'='*65}")
    print(f"  CENTRALIZED BASELINE SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Model':<14} {'Acc':>8} {'F1':>8} "
          f"{'AUC':>8} {'Precision':>10} {'Recall':>8}")
    print(f"  {'-'*60}")
    for name, m in summary.items():
        print(f"  {name:<14} "
              f"{m['accuracy']*100:>7.2f}%  "
              f"{m['f1']:>8.4f}  "
              f"{m['auc']:>8.4f}  "
              f"{m['precision']:>10.4f}  "
              f"{m['recall']:>8.4f}")
    print(f"{'='*65}")
    print(f"  Total time: {(time.time()-t_total)/60:.1f} min\n")

    # Save summary CSV
    rows = []
    for name, m in summary.items():
        cfg = MODEL_CONFIGS[name]
        rows.append({
            "model":           name,
            "accuracy":        m["accuracy"],
            "f1":              m["f1"],
            "auc":             m["auc"],
            "precision":       m["precision"],
            "recall":          m["recall"],
            "lr":              cfg["lr"],
            "weight_decay":    cfg["weight_decay"],
            "batch_size":      cfg["batch_size"],
            "unfreeze_depth":  cfg["unfreeze_depth"],
            "optimizer":       cfg["optimizer"],
            "scheduler":       cfg["scheduler"],
            "dropout_p":       cfg["dropout_p"],
            "label_smoothing": cfg["label_smoothing"],
            "grad_clip":       cfg["grad_clip"],
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS_DIR, "baseline_summary.csv"), index=False
    )
    print(f"  Results saved to {RESULTS_DIR}/")