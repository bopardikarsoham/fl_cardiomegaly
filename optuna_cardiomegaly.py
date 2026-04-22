"""
tune_baseline_cardiomegaly.py — Optuna hyperparameter search for cardiomegaly centralized baseline.

Searches over:
  lr, weight_decay, dropout_p, unfreeze_depth, batch_size

For each model (resnet18, densenet121, alexnet).
After finding best params, runs full training with best config.

Usage:
  python tune_baseline_cardiomegaly.py                    # tune all 3 models
  python tune_baseline_cardiomegaly.py --model resnet18   # tune single model
  python tune_baseline_cardiomegaly.py --model resnet18 --n_trials 30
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
)
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import HyperbandPruner
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ──────────────────────────────────────────
# CONFIG — update paths
# ──────────────────────────────────────────
DATASET_ROOT = ""       # ← change this
CSV_DIR      = "csvs/"  # ← change this
RESULTS_DIR  = "./optuna_results"
PLOTS_DIR    = "./optuna_plots"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,   exist_ok=True)

TUNE_EPOCHS  = 25    # epochs per Optuna trial
FULL_EPOCHS  = 75    # epochs for final best-param run
ES_PATIENCE  = 10    # early stopping patience on val F1
NUM_CLASSES  = 2

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)
print("Device:", device)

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
    if unfreeze_depth >= 4:
        for p in model.layer2.parameters():
            p.requires_grad = True
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(512, NUM_CLASSES),
    )
    return model




BUILDERS = {
    "resnet18": build_resnet18,
}

# ──────────────────────────────────────────
# Training loop (shared for tune + full run)
# ──────────────────────────────────────────
def train_model(model_name, cfg, max_epochs, trial=None, verbose=True):
    """
    trial: optuna.Trial — if provided, enables pruning
    Returns best val F1 and full epoch log
    """
    train_loader, val_loader = make_loaders(cfg["batch_size"])
    model     = BUILDERS[model_name](cfg["unfreeze_depth"], cfg["dropout_p"]).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.05))
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"], weight_decay=cfg["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(max_epochs // 3, 1), T_mult=2
    )

    best_f1    = 0.0
    best_wts   = None
    no_improve = 0
    log        = []

    for epoch in range(1, max_epochs + 1):
        # Train
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        # Evaluate
        model.eval()
        all_labels, all_preds, all_probs = [], [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                out   = model(images)
                probs = torch.softmax(out, dim=1)[:, 1]
                preds = torch.argmax(out, dim=1)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        import numpy as np
        y, yh, yp = np.array(all_labels), np.array(all_preds), np.array(all_probs)
        val_f1  = float(f1_score(y, yh, average="macro", zero_division=0))
        val_acc = float(accuracy_score(y, yh))
        try:
            val_auc = float(roc_auc_score(y, yp))
        except Exception:
            val_auc = 0.0

        log.append({
            "epoch": epoch, "loss": total_loss / len(train_loader),
            "accuracy": val_acc, "f1": val_f1, "auc": val_auc,
            "lr": optimizer.param_groups[0]["lr"],
        })

        if val_f1 > best_f1:
            best_f1    = val_f1
            best_wts   = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
            flag       = " <- best"
        else:
            no_improve += 1
            flag       = ""

        if verbose:
            print(f"  Ep {epoch:02d}/{max_epochs}  "
                  f"Loss {total_loss/len(train_loader):.4f}  "
                  f"Acc {val_acc*100:.2f}%  "
                  f"F1 {val_f1:.4f}  "
                  f"AUC {val_auc:.4f}{flag}")

        # Optuna pruning
        if trial is not None:
            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        if no_improve >= ES_PATIENCE:
            if verbose:
                print(f"  Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_wts)
    return best_f1, log, model


# ──────────────────────────────────────────
# Optuna plots
# ──────────────────────────────────────────
def plot_optuna_results(study, model_name):
    trials = [t for t in study.trials if t.value is not None]
    values = [t.value for t in trials]
    nums   = [t.number for t in trials]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(model_name + " — Optuna Search Results", fontsize=12, fontweight="bold")

    # Optimization history
    axes[0].plot(nums, values, "o-", color="#2E75B6", linewidth=1.5, markersize=4)
    axes[0].axhline(max(values), color="#ED7D31", linestyle="--", alpha=0.7, linewidth=1.5)
    axes[0].set_xlabel("Trial"); axes[0].set_ylabel("Val F1")
    axes[0].set_title("Optimization History")
    axes[0].text(0.98, 0.05, "Best: " + str(round(max(values), 4)),
                 transform=axes[0].transAxes, ha="right", color="#ED7D31")
    axes[0].grid(True, alpha=0.3)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Param importance (manual — top params by variance across trials)
    params = {}
    for t in trials:
        for k, v in t.params.items():
            params.setdefault(k, []).append(float(v) if isinstance(v, (int, float)) else 0)
    importance = {k: float(np.std(v)) for k, v in params.items()}
    keys   = sorted(importance, key=importance.get, reverse=True)
    vals   = [importance[k] for k in keys]
    colors = ["#2E75B6" if v == max(vals) else "#A9C9E8" for v in vals]
    axes[1].barh(keys, vals, color=colors)
    axes[1].set_xlabel("Std Dev (proxy for importance)")
    axes[1].set_title("Parameter Variance")
    axes[1].grid(True, alpha=0.3, axis="x")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, model_name + "_optuna_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Optuna plot saved: " + path)


def plot_full_run(log, model_name, best_params):
    df  = pd.DataFrame(log)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(model_name + " — Full Training Run (Best Config)",
                 fontsize=12, fontweight="bold")

    for ax, col, scale, unit, color, title, ylabel in [
        (axes[0], "accuracy", 100, "%",  "#2E75B6", "Accuracy",  "Accuracy (%)"),
        (axes[1], "f1",       1,   "",   "#ED7D31", "Macro F1",  "Macro F1"),
        (axes[2], "auc",      1,   "",   "#70AD47", "AUC-ROC",   "AUC-ROC"),
    ]:
        vals = df[col] * scale
        best_ep = df.loc[df["f1"].idxmax(), "epoch"]
        ax.plot(df["epoch"], vals, color=color, linewidth=2)
        ax.axvline(best_ep, color=color, linestyle="--", alpha=0.4, linewidth=1)
        ax.axhline(vals.max(), color=color, linestyle=":", alpha=0.3, linewidth=1)
        ax.scatter([best_ep], [vals[df["f1"].idxmax()]], color=color, s=60, zorder=5)
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.text(0.98, 0.05, "Best: " + str(round(vals.max(), 2)) + unit
                + " (ep " + str(int(best_ep)) + ")",
                transform=ax.transAxes, ha="right", fontsize=9, color=color)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, model_name + "_full_run.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Full run plot saved: " + path)


# ──────────────────────────────────────────
# Tune one model
# ──────────────────────────────────────────
def tune_model(model_name, n_trials):
    print("\n" + "=" * 60)
    print("  OPTUNA SEARCH: " + model_name.upper())
    print("  Trials: " + str(n_trials) + "  |  Epochs/trial: " + str(TUNE_EPOCHS))
    print("  Search space: lr, weight_decay, dropout_p, unfreeze_depth, batch_size")
    print("=" * 60 + "\n")

    def objective(trial):
        cfg = {
            "lr":            trial.suggest_float("lr",           1e-5, 1e-2, log=True),
            "weight_decay":  trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "dropout_p":     trial.suggest_float("dropout_p",    0.1,  0.5),
            "unfreeze_depth":trial.suggest_int(  "unfreeze_depth", 2,  4),
            "batch_size":    trial.suggest_categorical("batch_size", [16, 32]),
            "label_smoothing": 0.05,
            "grad_clip":       1.0,
        }
        try:
            best_f1, _, _ = train_model(
                model_name, cfg, max_epochs=TUNE_EPOCHS,
                trial=trial, verbose=False,
            )
        except optuna.exceptions.TrialPruned:
            raise
        print("  Trial " + str(trial.number).rjust(3)
              + " | lr=" + str(round(cfg["lr"], 6)).ljust(10)
              + " wd=" + str(round(cfg["weight_decay"], 6)).ljust(10)
              + " drop=" + str(round(cfg["dropout_p"], 3)).ljust(6)
              + " unfreeze=" + str(cfg["unfreeze_depth"])
              + " bs=" + str(cfg["batch_size"])
              + " | F1=" + str(round(best_f1, 4)))
        return best_f1

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42),
        pruner=HyperbandPruner(min_resource=5, max_resource=TUNE_EPOCHS, reduction_factor=3),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_val_f1 = study.best_value

    print("\n" + "=" * 60)
    print("  BEST PARAMS for " + model_name + " (val F1=" + str(round(best_val_f1, 4)) + "):")
    for k, v in best_params.items():
        print("    " + k + ": " + str(v))
    print("=" * 60)

    # Save study results
    trials_data = [
        {"trial": t.number, "value": t.value, **t.params}
        for t in study.trials if t.value is not None
    ]
    pd.DataFrame(trials_data).to_csv(
        os.path.join(RESULTS_DIR, model_name + "_optuna_trials.csv"), index=False
    )

    # Save best params
    with open(os.path.join(RESULTS_DIR, model_name + "_best_params.json"), "w") as f:
        json.dump({
            "model":      model_name,
            "best_f1":    best_val_f1,
            "params":     best_params,
            "n_trials":   n_trials,
        }, f, indent=2)
    print("  Saved: optuna_results/" + model_name + "_best_params.json")

    # Plot Optuna results
    plot_optuna_results(study, model_name)

    return best_params, best_val_f1


# ──────────────────────────────────────────
# Full run with best params
# ──────────────────────────────────────────
def full_run(model_name, best_params):
    print("\n" + "=" * 60)
    print("  FULL RUN: " + model_name.upper() + " with best params")
    print("  Epochs: " + str(FULL_EPOCHS) + "  Early stop patience: " + str(ES_PATIENCE))
    print("=" * 60 + "\n")

    cfg = {**best_params, "label_smoothing": 0.05, "grad_clip": 1.0}
    t0  = time.time()
    best_f1, log, model = train_model(
        model_name, cfg, max_epochs=FULL_EPOCHS,
        trial=None, verbose=True,
    )
    elapsed = time.time() - t0

    best_row = max(log, key=lambda r: r["f1"])
    print("\n  Best epoch: " + str(best_row["epoch"])
          + "  F1: " + str(round(best_f1, 4))
          + "  Acc: " + str(round(best_row["accuracy"]*100, 2)) + "%"
          + "  AUC: " + str(round(best_row["auc"], 4))
          + "  (" + str(round(elapsed/60, 1)) + " min)")

    # Save best model weights
    ckpt_path = os.path.join(RESULTS_DIR, model_name + "_optuna_best.pth")
    torch.save(model.state_dict(), ckpt_path)
    print("  Checkpoint saved: " + ckpt_path)

    # Save epoch log
    pd.DataFrame(log).to_csv(
        os.path.join(RESULTS_DIR, model_name + "_optuna_epochs.csv"), index=False
    )

    # Save metrics
    metrics = {**best_row, "params": best_params, "total_time_min": elapsed/60}
    with open(os.path.join(RESULTS_DIR, model_name + "_optuna_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot full run curves
    plot_full_run(log, model_name, best_params)

    return best_row


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    type=str, default="resnet18",
                        choices=["resnet18"])
    parser.add_argument("--n_trials", type=int, default=40,
                        help="Number of Optuna trials per model (default: 40)")
    parser.add_argument("--tune_only", action="store_true",
                        help="Only run Optuna search, skip full training run")
    parser.add_argument("--full_only", action="store_true",
                        help="Skip Optuna, load saved best params and run full training")
    args = parser.parse_args()

    models_to_run = ["resnet18"]

    summary = {}
    t_total = time.time()

    for model_name in models_to_run:
        print("\n" + "=" * 60)
        print("  MODEL: " + model_name.upper())
        print("=" * 60)

        # Load existing best params if --full_only
        if args.full_only:
            params_path = os.path.join(RESULTS_DIR, model_name + "_best_params.json")
            if not os.path.exists(params_path):
                print("  ERROR: No saved params at " + params_path)
                print("  Run without --full_only first to generate them.")
                continue
            with open(params_path) as f:
                best_params = json.load(f)["params"]
            print("  Loaded best params from " + params_path)
        else:
            best_params, best_tune_f1 = tune_model(model_name, args.n_trials)

        if args.tune_only:
            print("\n  --tune_only set, skipping full run.")
            print("  To run full training: python tune_baseline_cardiomegaly.py"
                  " --model " + model_name + " --full_only")
            continue

        result = full_run(model_name, best_params)
        summary[model_name] = result

    if not args.tune_only and summary:
        print("\n" + "=" * 65)
        print("  OPTUNA BASELINE SUMMARY")
        print("=" * 65)
        print("  " + "Model".ljust(14) + "Acc".rjust(9) + "F1".rjust(9)
              + "AUC".rjust(9) + "Best Ep".rjust(10))
        print("  " + "-" * 51)
        for name, m in summary.items():
            print("  " + name.ljust(14)
                  + str(round(m["accuracy"]*100, 2)).rjust(8) + "%"
                  + str(round(m["f1"], 4)).rjust(9)
                  + str(round(m["auc"], 4)).rjust(9)
                  + str(m["epoch"]).rjust(10))
        print("=" * 65)
        print("  Total time: " + str(round((time.time()-t_total)/60, 1)) + " min")
        print("  Checkpoints: optuna_results/<model>_optuna_best.pth")
        print("  Best params: optuna_results/<model>_best_params.json")