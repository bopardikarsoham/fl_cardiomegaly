"""
gradcam_cardiomegaly.py — GradCAM visualization for cardiomegaly ResNet-18

Generates GradCAM overlays for N random samples from train and val sets.
Output style: title "Cardiomegaly? true:X pred[no/yes]:[X.XXX X.XXX]"
Also generates confusion matrix on full val set.

Usage:
  python gradcam_cardiomegaly.py
  python gradcam_cardiomegaly.py --n_samples 5 --seed 42
"""

import os, argparse, random, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ── CONFIG ────────────────────────────────────────────────────
DATASET_ROOT = ""       # ← update to your CheXpert root
CSV_DIR      = "csvs/"  # ← update
CHECKPOINT   = "./perfedavg_cardio_checkpoints/perfedavg_alpha1.0_c10_seed42_best.pth"
OUTPUT_DIR   = "./gradcam_outputs"
NUM_CLASSES  = 2
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)

# ── Model ─────────────────────────────────────────────────────
def build_model():
    params_path = "./optuna_results/resnet18_best_params.json"
    params = {"dropout_p": 0.451, "unfreeze_depth": 4}
    if os.path.exists(params_path):
        with open(params_path) as f:
            params = json.load(f)["params"]
    model = resnet18(weights=None)
    for p in model.parameters():
        p.requires_grad = False
    ud = int(params.get("unfreeze_depth", 4))
    if ud >= 2:
        for p in model.layer4.parameters(): p.requires_grad = True
    if ud >= 3:
        for p in model.layer3.parameters(): p.requires_grad = True
    if ud >= 4:
        for p in model.layer2.parameters(): p.requires_grad = True
    model.fc = nn.Sequential(
        nn.Dropout(p=float(params.get("dropout_p", 0.451))),
        nn.Linear(512, NUM_CLASSES),
    )
    return model

# ── Dataset ───────────────────────────────────────────────────
class CheXpertDataset(Dataset):
    def __init__(self, csv_paths, dataset_root, transform=None):
        dfs = []
        for path, label in csv_paths:
            df = pd.read_csv(path)
            df["label"] = label
            dfs.append(df)
        self.df = pd.concat(dfs, ignore_index=True).reset_index(drop=True)
        self.dataset_root = dataset_root
        self.transform    = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = os.path.join(self.dataset_root, row["Path"])
        label    = int(row["label"])
        img      = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, row["Path"]

# ── GradCAM ───────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model):
        self.model       = model
        self.activations = None
        self.gradients   = None
        self.model.layer4.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach()))
        self.model.layer4.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def generate(self, inp, target_class):
        self.model.zero_grad()
        out   = self.model(inp)
        score = out[0, target_class]
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam     = torch.relu((weights * self.activations).sum(dim=1)).squeeze()
        cam     = cam.cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        cam = np.array(
            Image.fromarray((cam * 255).astype(np.uint8))
                 .resize((224, 224), Image.BILINEAR)
        ) / 255.0
        return cam

def apply_colormap(orig_pil, cam):
    img_arr = np.array(orig_pil.resize((224, 224)).convert("RGB"))
    heatmap = (cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)
    gray    = np.stack([img_arr.mean(axis=2)]*3, axis=2).astype(np.uint8)
    blended = (0.5 * heatmap + 0.5 * gray).astype(np.uint8)
    return blended

# ── GradCAM plot for N samples ────────────────────────────────
def gradcam_samples(model, gc, ds, indices, title_prefix, out_path):
    n = len(indices)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 5))
    if n == 1: axes = [axes]

    for col, idx in enumerate(indices):
        img_tensor, true_label, path = ds[idx]
        inp = img_tensor.unsqueeze(0).to(device).requires_grad_(True)

        with torch.no_grad():
            out  = model(inp.detach())
            prob = torch.softmax(out, dim=1)[0].cpu().numpy()
        pred_class = int(np.argmax(prob))

        # GradCAM needs grad enabled
        inp2 = img_tensor.unsqueeze(0).to(device).requires_grad_(True)
        cam  = gc.generate(inp2, pred_class)

        orig_img = Image.open(os.path.join(DATASET_ROOT, path)).convert("RGB")
        overlay  = apply_colormap(orig_img, cam)

        ax = axes[col]
        ax.imshow(overlay)
        ax.set_title(
            f"Cardiomegaly?\ntrue:{true_label}\n"
            f"pred[no/yes]:[{prob[0]:.3f} {prob[1]:.3f}]",
            fontsize=9, fontweight="bold"
        )
        ax.axis("on")

    fig.suptitle(title_prefix, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")

# ── Confusion matrix ──────────────────────────────────────────
def plot_confusion_matrix(model, ds, out_path):
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    all_true, all_pred = [], []
    model.eval()
    with torch.no_grad():
        for imgs, labels, _ in loader:
            imgs  = imgs.to(device)
            preds = torch.argmax(model(imgs), dim=1).cpu().numpy()
            all_true.extend(labels.numpy())
            all_pred.extend(preds)

    cm_arr = confusion_matrix(all_true, all_pred)
    disp   = ConfusionMatrixDisplay(cm_arr, display_labels=["No", "Yes"])
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Cardiomegaly?", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Test", fontsize=12)
    for text in ax.texts:
        text.set_fontsize(22)
        text.set_fontweight("bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")

# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=5)
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Device: {device}")
    model = build_model().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout): m.p = 0.0

    gc = GradCAM(model)

    norm_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ])

    # Train samples
    train_ds = CheXpertDataset(
        [(os.path.join(CSV_DIR,"train_cardiomegaly.csv"),1),
         (os.path.join(CSV_DIR,"train_control.csv"),0)],
        DATASET_ROOT, norm_tf)
    gradcam_samples(model, gc, train_ds,
                    random.sample(range(len(train_ds)), args.n_samples),
                    "GradCAM — Per-FedAvg Best Model (α=1.0, c=10) — Train Samples",
                    os.path.join(OUTPUT_DIR, "gradcam_train.png"))

    # Val samples
    val_ds = CheXpertDataset(
        [(os.path.join(CSV_DIR,"val_cardiomegaly.csv"),1),
         (os.path.join(CSV_DIR,"val_control.csv"),0)],
        DATASET_ROOT, norm_tf)
    gradcam_samples(model, gc, val_ds,
                    random.sample(range(len(val_ds)), args.n_samples),
                    "GradCAM — Per-FedAvg Best Model (α=1.0, c=10) — Val Samples",
                    os.path.join(OUTPUT_DIR, "gradcam_val.png"))

    # Confusion matrix
    plot_confusion_matrix(model, val_ds,
                          os.path.join(OUTPUT_DIR, "confusion_matrix.png"))

    print("\nDone! Outputs saved to gradcam_outputs/")
    print("  gradcam_train.png    — 5 train samples with heatmap")
    print("  gradcam_val.png      — 5 val samples with heatmap")
    print("  confusion_matrix.png — full val set")
