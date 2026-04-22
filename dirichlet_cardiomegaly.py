"""
prepare_cardiomegaly.py — CheXpert Cardiomegaly Dataset Preparation for FL
===========================================================================

Loads cardiomegaly / control JPEG images from CheXpert CSVs,
converts them to normalized (3, 224, 224) float32 tensors,
and partitions them into per-client .npz files using Dirichlet sampling.

Output mirrors the UATR shipsear_fl structure exactly so the same
simulate_uatr.py / run_all_uatr.py pipeline works without changes.

Classes:
  0 -> Control (no cardiomegaly)
  1 -> Cardiomegaly

Output structure:
  output_root/
    centralized/
      train.npz       -- full training set (for centralized baseline)
      test.npz        -- full val set
    niid_alpha{alpha}_c{n_clients}/
      train/
        0.npz ... (n_clients-1).npz
      test/
        0.npz ... (n_clients-1).npz
      partition_stats.json

Usage:
  python prepare_cardiomegaly.py \\
      --data_root /Users/sohamb172/Desktop/EECE7205 \\
      --output_root ./cardiomegaly_fl \\
      --n_clients 5 10 \\
      --alphas 0.1 1.0 10.0

  # data_root should be the folder that CONTAINS CheXpert-v1.0-small/
  # CSVs should be in data_root/ as:
  #   train_cardiomegaly.csv, train_control.csv
  #   val_cardiomegaly.csv,   val_control.csv
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────
IMG_SIZE    = 224
NUM_CLASSES = 2

# ImageNet normalization (same as cardiomegaly simulate.py)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

CLASS_NAMES = {0: "Control", 1: "Cardiomegaly"}

TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.Grayscale(num_output_channels=3),   # CheXpert is grayscale
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


# ─────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ─────────────────────────────────────────
# Build full dataset from CSVs
# ─────────────────────────────────────────
def load_images_from_csv(csv_path: str, data_root: str, label: int) -> tuple:
    """Load all images from a CSV, return (X, y) arrays."""
    df       = pd.read_csv(csv_path)
    data_root = Path(data_root)
    X, y     = [], []

    for _, row in tqdm(df.iterrows(), total=len(df),
                       desc=f"Loading {Path(csv_path).stem}"):
        img_path = data_root / row["Path"]
        if not img_path.exists():
            print(f"  [WARN] Missing: {img_path}")
            continue
        try:
            img    = Image.open(img_path).convert("RGB")
            tensor = TRANSFORM(img)                          # (3, 224, 224)
            X.append(tensor.numpy().astype(np.float32))
            y.append(label)
        except Exception as e:
            print(f"  [WARN] Failed {img_path}: {e}")

    return np.stack(X, axis=0), np.array(y, dtype=np.int64)


def build_dataset(csv_dir: str, dataset_root: str) -> tuple:
    """
    Loads train and val splits from the four CSVs.

    csv_dir      — folder containing the 4 CSV files
    dataset_root — folder containing CheXpert-v1.0-small/
                   (image path = dataset_root / row["Path"])

    Returns:
        X_train, y_train  — combined cardiomegaly + control train
        X_val,   y_val    — combined cardiomegaly + control val
    """
    csv_dir = Path(csv_dir)

    print("\n[1/4] Loading training images...")
    Xc_tr, yc_tr = load_images_from_csv(csv_dir / "train_cardiomegaly.csv", dataset_root, label=1)
    Xn_tr, yn_tr = load_images_from_csv(csv_dir / "train_control.csv",      dataset_root, label=0)
    X_train = np.concatenate([Xc_tr, Xn_tr], axis=0)
    y_train = np.concatenate([yc_tr, yn_tr], axis=0)

    print("\n[2/4] Loading validation images...")
    Xc_val, yc_val = load_images_from_csv(csv_dir / "val_cardiomegaly.csv", dataset_root, label=1)
    Xn_val, yn_val = load_images_from_csv(csv_dir / "val_control.csv",      dataset_root, label=0)
    X_val = np.concatenate([Xc_val, Xn_val], axis=0)
    y_val = np.concatenate([yc_val, yn_val], axis=0)

    # Shuffle
    rng = np.random.default_rng(42)
    tr_idx  = rng.permutation(len(y_train))
    val_idx = rng.permutation(len(y_val))
    X_train, y_train = X_train[tr_idx], y_train[tr_idx]
    X_val,   y_val   = X_val[val_idx],  y_val[val_idx]

    print(f"\n  Train: {len(y_train)} samples "
          f"(cardiomegaly={int((y_train==1).sum())}, control={int((y_train==0).sum())})")
    print(f"  Val  : {len(y_val)} samples "
          f"(cardiomegaly={int((y_val==1).sum())},   control={int((y_val==0).sum())})")

    return X_train, y_train, X_val, y_val


# ─────────────────────────────────────────
# Dirichlet partitioning (same as UATR)
# ─────────────────────────────────────────
def dirichlet_partition(
    y: np.ndarray,
    n_clients: int,
    alpha: float,
    rng: np.random.Generator,
    min_samples: int = 1,
) -> list:
    n_classes    = len(np.unique(y))
    client_idxs  = [[] for _ in range(n_clients)]

    for cls in range(n_classes):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        proportions = rng.dirichlet([alpha] * n_clients)
        splits      = (proportions * len(cls_indices)).astype(int)
        splits[-1]  = len(cls_indices) - splits[:-1].sum()   # fix rounding

        start = 0
        for cid, count in enumerate(splits):
            client_idxs[cid].extend(cls_indices[start:start + count].tolist())
            start += count

    for i, idxs in enumerate(client_idxs):
        if len(idxs) < min_samples:
            print(f"  [WARN] Client {i} has only {len(idxs)} samples. "
                  f"Consider larger alpha or fewer clients.")

    return client_idxs


# ─────────────────────────────────────────
# Save .npz splits
# ─────────────────────────────────────────
def save_splits(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    client_idxs: list,
    output_dir: str,
    seed: int = 42,
):
    """
    For each client, take their assigned TRAIN indices and split into
    local train / test using the global val set proportionally.
    The global val set is also split per-client using the same Dirichlet
    assignment applied to val indices.
    """
    train_dir = Path(output_dir) / "train"
    test_dir  = Path(output_dir) / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    stats = {}
    for cid, idxs in enumerate(client_idxs):
        idxs = np.array(idxs, dtype=np.int64)
        if len(idxs) == 0:
            print(f"  [WARN] Client {cid} has 0 samples, skipping.")
            continue

        X_c = X_train[idxs]
        y_c = y_train[idxs]

        # 80/20 local train/test split
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_c, y_c, test_size=0.2, stratify=y_c, random_state=seed
            )
        except ValueError:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_c, y_c, test_size=0.2, random_state=seed
            )

        np.savez_compressed(train_dir / f"{cid}.npz", data=X_tr, targets=y_tr)
        np.savez_compressed(test_dir  / f"{cid}.npz", data=X_te, targets=y_te)

        class_dist = {int(c): int((y_c == c).sum()) for c in np.unique(y_c)}
        stats[f"client_{cid}"] = {
            "total_samples":    int(len(idxs)),
            "train_samples":    int(len(y_tr)),
            "test_samples":     int(len(y_te)),
            "class_distribution": class_dist,
        }

        print(f"  Client {cid:2d}: {len(y_tr):4d} train  {len(y_te):3d} test  "
              f"classes={sorted(class_dist.keys())}  "
              f"(pos={class_dist.get(1,0)}, neg={class_dist.get(0,0)})")

    stats_path = Path(output_dir) / "partition_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats saved: {stats_path}")


# ─────────────────────────────────────────
# Save centralized baseline
# ─────────────────────────────────────────
def save_centralized(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    output_root: str,
):
    cent_dir = Path(output_root) / "centralized"
    cent_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cent_dir / "train.npz", data=X_train, targets=y_train)
    np.savez_compressed(cent_dir / "test.npz",  data=X_val,   targets=y_val)
    print(f"\n  Centralized saved: {cent_dir}/")
    print(f"    train.npz: {X_train.shape}  test.npz: {X_val.shape}")


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Prepare CheXpert cardiomegaly dataset for FL"
    )
    parser.add_argument("--dataset_root", type=str, required=True,
                        help="Folder containing CheXpert-v1.0-small/ (images)")
    parser.add_argument("--csv_dir",      type=str, default="./csvs",
                        help="Folder containing the 4 CSV files (default: ./csvs)")
    parser.add_argument("--output_root", type=str, default="./cardiomegaly_fl",
                        help="Root for output partitions")
    parser.add_argument("--n_clients",   type=int, nargs="+", default=[5, 10],
                        help="Number of clients (e.g. 5 10)")
    parser.add_argument("--alphas",      type=float, nargs="+",
                        default=[0.1, 1.0, 10.0],
                        help="Dirichlet alpha values")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    print("=" * 60)
    print("  CheXpert Cardiomegaly - FL Dataset Preparation")
    print("=" * 60)
    print(f"  Dataset root: {args.dataset_root}")
    print(f"  CSV dir     : {args.csv_dir}")
    print(f"  Output root : {args.output_root}")
    print(f"  Clients     : {args.n_clients}")
    print(f"  Alphas      : {args.alphas}")
    print(f"  Seed        : {args.seed}")
    print(f"  Image size  : {IMG_SIZE}x{IMG_SIZE}, normalized (ImageNet stats)")
    print(f"  Classes     : 0=Control, 1=Cardiomegaly")

    # Load all images
    X_train, y_train, X_val, y_val = build_dataset(args.csv_dir, args.dataset_root)

    # Save centralized baseline
    print("\n[3/4] Saving centralized baseline...")
    save_centralized(X_train, y_train, X_val, y_val, args.output_root)

    # Generate all Dirichlet partitions
    total = len(args.n_clients) * len(args.alphas)
    print(f"\n[4/4] Generating {total} partition configurations...")

    for n_clients in args.n_clients:
        for alpha in args.alphas:
            tag        = f"niid_alpha{alpha}_c{n_clients}"
            output_dir = Path(args.output_root) / tag
            print(f"\n--- {n_clients} clients, alpha={alpha} -> {output_dir}")

            rng         = np.random.default_rng(args.seed)
            client_idxs = dirichlet_partition(y_train, n_clients, alpha, rng)
            save_splits(X_train, y_train, X_val, y_val,
                        client_idxs, str(output_dir), seed=args.seed)

    print("\n" + "=" * 60)
    print("  Done! All partitions saved.")
    print("=" * 60)
    print(f"\n  Output structure:")
    print(f"    {args.output_root}/centralized/train.npz  (centralized baseline)")
    print(f"    {args.output_root}/centralized/test.npz")
    for n in args.n_clients:
        for a in args.alphas:
            print(f"    {args.output_root}/niid_alpha{a}_c{n}/train/  test/")
    print(f"\n  NPZ keys: 'data' (N,3,224,224) float32  'targets' (N,) int64")
    print(f"  Same format as UATR — simulate.py works unchanged.")


if __name__ == "__main__":
    main()