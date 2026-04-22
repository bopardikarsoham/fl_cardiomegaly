"""
ditto_cardiomegaly.py — Ditto for Cardiomegaly

Maintains global model w + personal model v_i per client.
Evaluates using personal model v_i. (CheXpert)

Hyperparams transferred from Optuna centralized tuning:
  LR             = 4.166e-4
  WEIGHT_DECAY   = 3.287e-5
  DROPOUT        = 0.451
  UNFREEZE_DEPTH = 4  (layer2 + layer3 + layer4)
  BATCH_SIZE     = 16

Valid configs (from prepare_cardiomegaly.py):
  alpha=0.1  : c=5 only (c=10, c=15 had 0-sample clients)
  alpha=1.0  : c=5, c=10, c=15
  alpha=5.0  : c=5, c=10, c=15
  alpha=10.0 : c=5, c=10, c=15

Output goes to dedicated folders:
  cardiomegaly_results/
  cardiomegaly_plots/
  cardiomegaly_logs/

Usage:
  # Single config (recommended — run one at a time)
  python run_fedavg_cardiomegaly.py --alpha 1.0 --clients 5
  python run_fedavg_cardiomegaly.py --alpha 0.1 --clients 5

  # All configs
  python run_fedavg_cardiomegaly.py
"""

import os, sys, time, argparse, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import (
    f1_score, accuracy_score, roc_auc_score,
    precision_score, recall_score, confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import flwr as fl
from flwr.simulation import start_simulation
from flwr.server.strategy import FedAvg
from flwr.common import ndarrays_to_parameters, Context
from typing import List, Dict, Tuple

import ray
import copy
os.environ["RAY_DEDUP_LOGS"]      = "0"
os.environ["RAY_DISABLE_METRICS"] = "1"

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
DATA_ROOT   = "./cardiomegaly_fl"   # ← update to your npz partition folder
RESULTS_DIR = "./ditto_cardio_results"
PLOTS_DIR   = "./ditto_cardio_plots"
LOGS_DIR    = "./ditto_cardio_logs"

NUM_ROUNDS   = 50
LOCAL_EPOCHS = 3
NUM_CLASSES  = 2
SEEDS        = [42]

LAM = 0.1   # personalization weight — tune via --run_tune

# Optuna-tuned centralized hyperparams — transferred to FL
LR             = 4.166e-4
WEIGHT_DECAY   = 3.287e-5
DROPOUT        = 0.451
UNFREEZE_DEPTH = 4     # layer2 + layer3 + layer4
BATCH_SIZE     = 16

# Same 6 configs as UATR for direct comparability
COMBINATIONS = [
    (10.0, 5), (10.0, 10),
    (1.0,  5), (1.0,  10),
    (0.1,  5), (0.1,  10),
]

COLORS = {
    (10.0, 5):  "#2E75B6", (10.0, 10): "#378ADD",
    (1.0,  5):  "#70AD47", (1.0,  10): "#639922",
    (0.1,  5):  "#ED7D31", (0.1,  10): "#C00000",
}
LABELS = {
    (10.0, 5):  "a=10.0 c5",  (10.0, 10): "a=10.0 c10",
    (1.0,  5):  "a=1.0  c5",  (1.0,  10): "a=1.0  c10",
    (0.1,  5):  "a=0.1  c5",  (0.1,  10): "a=0.1  c10",
}

CKPT_DIR = "./ditto_cardio_checkpoints"

for d in [RESULTS_DIR, PLOTS_DIR, LOGS_DIR, CKPT_DIR]:
    os.makedirs(d, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)

ALGO = "ditto"

_personal_models: dict = {}  # persists personal models across rounds

# ─────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False

# ─────────────────────────────────────────
# Tee
# ─────────────────────────────────────────
class Tee:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log      = open(filepath, "w", buffering=1)
    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()
        sys.stdout = self.terminal

# ─────────────────────────────────────────
# Dataset — loads .npz partition files
# ─────────────────────────────────────────
class NPZDataset(Dataset):
    def __init__(self, npz_path):
        d            = np.load(npz_path)
        self.data    = torch.from_numpy(d["data"])
        self.targets = torch.from_numpy(d["targets"])
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx].long()

def get_client_loaders(data_dir: str, client_id: int):
    td = NPZDataset(os.path.join(data_dir, "train", str(client_id) + ".npz"))
    vd = NPZDataset(os.path.join(data_dir, "test",  str(client_id) + ".npz"))
    return (DataLoader(td, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0),
            DataLoader(vd, batch_size=BATCH_SIZE, shuffle=False, num_workers=0))

# ─────────────────────────────────────────
# Model — Optuna-tuned config
# ─────────────────────────────────────────
def get_model():
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    # unfreeze_depth=4: layer2 + layer3 + layer4
    for p in model.layer4.parameters():
        p.requires_grad = True
    for p in model.layer3.parameters():
        p.requires_grad = True
    for p in model.layer2.parameters():
        p.requires_grad = True
    model.fc = nn.Sequential(
        nn.Dropout(p=DROPOUT),
        nn.Linear(512, NUM_CLASSES),
    )
    return model

# ─────────────────────────────────────────
# Evaluate — binary classification
# ─────────────────────────────────────────
def evaluate_model(model, loader, dev=None):
    if dev is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(dev), labels.to(dev)
            out   = model(images)
            probs = torch.softmax(out, dim=1)[:, 1]  # prob of cardiomegaly
            preds = torch.argmax(out, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    y, yh, yp = np.array(all_labels), np.array(all_preds), np.array(all_probs)
    acc  = float(accuracy_score(y, yh))
    f1   = float(f1_score(y, yh, average="macro", zero_division=0))
    prec = float(precision_score(y, yh, average="macro", zero_division=0))
    rec  = float(recall_score(y, yh, average="macro", zero_division=0))
    cm   = confusion_matrix(y, yh, labels=[0, 1]).tolist()
    try:
        auc = float(roc_auc_score(y, yp))  # binary AUC
    except ValueError:
        auc = 0.0
    return acc, f1, auc, prec, rec, cm

def progress_bar(current, total, width=30):
    filled = int(width * current / total)
    return "[" + chr(9608)*filled + chr(9617)*(width-filled) + "] " + str(current) + "/" + str(total)

# ─────────────────────────────────────────
# Per-run plot
# ─────────────────────────────────────────
def plot_run(log, run_name):
    df = pd.DataFrame(log)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(run_name.replace("_", " "), fontsize=11, fontweight="bold")
    for ax, col, scale, unit, color, title, ylabel in [
        (ax1, "accuracy", 100, "%",  "#2E75B6", "Accuracy per round", "Accuracy (%)"),
        (ax2, "f1",       1,   "",   "#ED7D31", "Macro F1 per round",  "Macro F1"),
    ]:
        vals = df[col] * scale
        ax.plot(df["round"], vals, color=color, linewidth=2)
        ax.axhline(vals.max(), color=color, linestyle="--", alpha=0.4, linewidth=1)
        ax.set_title(title); ax.set_xlabel("Round"); ax.set_ylabel(ylabel)
        ax.text(0.98, 0.05, "Best: " + str(round(vals.max(), 2)) + unit,
                transform=ax.transAxes, ha="right", fontsize=9, color=color)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax2.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, run_name + "_curves.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────
# Combined plots
# ─────────────────────────────────────────
def plot_combined(mean_logs):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Ditto Cardiomegaly — All Configurations",
                 fontsize=12, fontweight="bold")
    for key, df in mean_logs.items():
        _, alpha, nc = key
        if (alpha, nc) not in COLORS:
            continue
        color = COLORS[(alpha, nc)]
        label = LABELS[(alpha, nc)]
        ls    = "-" if nc == 5 else ("--" if nc == 10 else ":")
        axes[0].plot(df["round"], df["accuracy"]*100,
                     color=color, linestyle=ls, linewidth=2, label=label)
        axes[1].plot(df["round"], df["f1"],
                     color=color, linestyle=ls, linewidth=2, label=label)
    for ax, ylabel, title in [
        (axes[0], "Accuracy (%)", "Accuracy vs Round"),
        (axes[1], "Macro F1",    "Macro F1 vs Round"),
    ]:
        ax.set_title(title); ax.set_xlabel("Round"); ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7, framealpha=0.8, ncol=2)
    axes[1].set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ditto_combined_accuracy_f1.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Combined: cardiomegaly_plots/fedavg_combined_accuracy_f1.png")


def plot_summary_bar(rows):
    df     = pd.DataFrame(rows).sort_values("mean_best_accuracy", ascending=False)
    labels = df["config"].tolist()
    x      = np.arange(len(labels))
    width  = 0.35
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - width/2, df["mean_best_accuracy"]*100, width,
           yerr=df["std_best_accuracy"]*100, capsize=4,
           label="Best Accuracy (%)", color="#2E75B6", alpha=0.85)
    ax.bar(x + width/2, df["mean_best_f1"]*100, width,
           yerr=df["std_best_f1"]*100, capsize=4,
           label="Best F1 x 100", color="#ED7D31", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=25, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Ditto Cardiomegaly — Best Accuracy & F1", fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="y")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ditto_summary_bar.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Summary bar: cardiomegaly_plots/fedavg_summary_bar.png")

# ─────────────────────────────────────────
# Single simulation run
# ─────────────────────────────────────────
def run_simulation(
    alpha: float, num_clients: int, seed: int,
    lam: float = LAM,
    max_rounds: int = NUM_ROUNDS,
    dropout: float = 0.0,
    save_plots: bool = True,
) -> List[dict]:
    if ray.is_initialized():
        ray.shutdown()
    global _personal_models
    _personal_models = {}
    set_seed(seed)
    run_name = (ALGO + "_alpha" + str(alpha) + "_c" + str(num_clients)
                + "_seed" + str(seed))
    data_dir = os.path.join(DATA_ROOT,
                            "niid_alpha" + str(alpha) + "_c" + str(num_clients))

    run_log: List[dict]      = []
    round_times: List[float] = []
    round_start  = [0.0]
    best_f1      = [0.0]
    best_model_state = [None]

    last_params = [None]  # stores params from most recent aggregate_fit

    class _Strategy(FedAvg):
        def aggregate_fit(self, server_round, results, failures):
            round_start[0] = time.time()
            agg = super().aggregate_fit(server_round, results, failures)
            if agg[0] is not None:
                import flwr.common as flwr_common
                last_params[0] = flwr_common.parameters_to_ndarrays(agg[0])
            return agg

        def aggregate_evaluate(self, server_round, results, failures):
            aggregated = super().aggregate_evaluate(server_round, results, failures)
            elapsed    = time.time() - round_start[0]
            round_times.append(elapsed)

            accs, f1s, aucs = [], [], []
            for _, r in results:
                m = r.metrics
                if "accuracy" in m: accs.append(m["accuracy"])
                if "f1"       in m: f1s.append(m["f1"])
                if "auc"      in m: aucs.append(m["auc"])

            avg_acc = float(np.mean(accs)) * 100 if accs else 0.0
            avg_f1  = float(np.mean(f1s))         if f1s  else 0.0
            avg_auc = float(np.mean(aucs))         if aucs else 0.0

            run_log.append({
                "run": run_name, "algo": ALGO, "round": server_round,
                "alpha": alpha, "num_clients": num_clients, "seed": seed,
                "accuracy": avg_acc / 100, "f1": avg_f1,
                "auc": avg_auc, "time": elapsed, "dropout": dropout, "lam": lam,
            })

            bar  = progress_bar(server_round, max_rounds)
            eta  = np.mean(round_times) * (max_rounds - server_round)
            prev = run_log[-2]["accuracy"]*100 if len(run_log) > 1 else avg_acc
            sign = "+" if avg_acc - prev >= 0 else ""
            delta = "(" + sign + str(round(avg_acc - prev, 2)) + "%)"

            print("  Round " + str(server_round).zfill(2) + "/" + str(max_rounds)
                  + "  " + bar)
            print("           Accuracy  : " + str(round(avg_acc, 2)) + "%  " + delta)
            print("           F1 (macro): " + str(round(avg_f1, 4))
                  + "  |  AUC: " + str(round(avg_auc, 4)))
            print("           Time      : " + str(round(elapsed, 1))
                  + "s  |  ETA: " + str(round(eta, 0)) + "s")
            print("")

            # Save checkpoint if best F1 so far
            if avg_f1 > best_f1[0]:
                best_f1[0] = avg_f1
                if last_params[0] is not None:
                    best_model_state[0] = last_params[0]

            if server_round == max_rounds:
                best_acc_val = max(r["accuracy"] for r in run_log) * 100
                best_f1_val  = max(r["f1"]       for r in run_log)
                print("-" * 58)
                print("  Done!  Best Acc: " + str(round(best_acc_val, 2))
                      + "%  Best F1: " + str(round(best_f1_val, 4)))
                print("  Total time: " + str(round(sum(round_times), 0)) + "s")
                print("-" * 58 + "\n")

            return aggregated

    class _Client(fl.client.NumPyClient):
        def __init__(self, client_id):
            self.client_id = client_id
            self._device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model     = get_model().to(self._device)   # global model
            self.personal  = get_model().to(self._device)   # personal model
            self.criterion = nn.CrossEntropyLoss()
            self.opt_global = optim.Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=LR, weight_decay=WEIGHT_DECAY,
            )
            self.opt_personal = optim.Adam(
                filter(lambda p: p.requires_grad, self.personal.parameters()),
                lr=LR, weight_decay=WEIGHT_DECAY,
            )
            self.train_loader, self.test_loader = get_client_loaders(data_dir, client_id)

        def get_parameters(self, config):
            return [v.cpu().numpy() for v in self.model.state_dict().values()]

        def set_parameters(self, params):
            sd = dict(zip(self.model.state_dict().keys(),
                          [torch.tensor(p) for p in params]))
            self.model.load_state_dict(sd, strict=True)
            # Restore personal model from store; init from global on first round
            if self.client_id in _personal_models:
                self.personal.load_state_dict(_personal_models[self.client_id])
            else:
                self.personal.load_state_dict(copy.deepcopy(sd))
                self.opt_personal = optim.Adam(
                    filter(lambda p: p.requires_grad, self.personal.parameters()),
                    lr=LR, weight_decay=WEIGHT_DECAY,
                )

        def fit(self, parameters, config):
            self.set_parameters(parameters)
            lam = config.get("lam", LAM)
            # Step 1: update global model (FedAvg style)
            self.model.train()
            for _ in range(config.get("local_epochs", LOCAL_EPOCHS)):
                for images, labels in self.train_loader:
                    images, labels = images.to(self._device), labels.to(self._device)
                    self.opt_global.zero_grad()
                    self.criterion(self.model(images), labels).backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.opt_global.step()
            # Step 2: update personal model toward global
            global_params = [p.detach().clone() for p in self.model.parameters() if p.requires_grad]
            self.personal.train()
            for _ in range(config.get("local_epochs", LOCAL_EPOCHS)):
                for images, labels in self.train_loader:
                    images, labels = images.to(self._device), labels.to(self._device)
                    self.opt_personal.zero_grad()
                    loss = self.criterion(self.personal(images), labels)
                    prox = torch.tensor(0.0, device=self._device)
                    for v, w in zip(
                        (p for p in self.personal.parameters() if p.requires_grad),
                        global_params,
                    ):
                        prox = prox + torch.sum((v - w) ** 2)
                    loss = loss + (lam / 2.0) * prox
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.personal.parameters(), 1.0)
                    self.opt_personal.step()
            _personal_models[self.client_id] = copy.deepcopy(self.personal.state_dict())
            return self.get_parameters(config), len(self.train_loader.dataset), {}

        def evaluate(self, parameters, config):
            self.set_parameters(parameters)
            # Evaluate personal model
            acc, f1, auc, prec, rec, cm = evaluate_model(self.personal, self.test_loader, self._device)
            return float(1 - acc), len(self.test_loader.dataset), {
                "accuracy": float(acc), "f1": float(f1), "auc": float(auc),
                "precision": float(prec), "recall": float(rec),
            }

    def client_fn(context: Context) -> fl.client.Client:
        return _Client(int(context.node_config["partition-id"])).to_client()

    active = max(1, int(num_clients * (1.0 - dropout)))
    initial_params = ndarrays_to_parameters(
        [v.cpu().numpy() for v in get_model().state_dict().values()]
    )
    strategy = _Strategy(
        fraction_fit=(1.0 - dropout), fraction_evaluate=(1.0 - dropout),
        min_fit_clients=active,
        min_evaluate_clients=active,
        min_available_clients=num_clients,
        initial_parameters=initial_params,
        on_fit_config_fn=lambda r: {"local_epochs": LOCAL_EPOCHS, "round": r, "lam": lam},
    )
    start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=max_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0 if not torch.cuda.is_available() else 0.25},
    )

    ray.shutdown()

    csv_path = os.path.join(RESULTS_DIR, run_name + "_rounds.csv")
    pd.DataFrame(run_log).to_csv(csv_path, index=False)
    if save_plots:
        plot_run(run_log, run_name)
        print("  Plot saved: cardiomegaly_plots/" + run_name + "_curves.png")

    # Save final global model as checkpoint
    # In Flower simulation the global model lives inside strategy params
    # Reconstruct from the ndarrays stored in best_model_state
    ckpt_path = os.path.join(CKPT_DIR, run_name + "_best.pth")
    if best_model_state[0] is not None:
        ckpt_model = get_model()
        sd = dict(zip(ckpt_model.state_dict().keys(),
                      [torch.tensor(p) for p in best_model_state[0]]))
        ckpt_model.load_state_dict(sd, strict=True)
        torch.save(ckpt_model.state_dict(), ckpt_path)
        print("  Checkpoint: cardiomegaly_checkpoints/" + run_name + "_best.pth")

    return run_log

# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam",     type=float, default=LAM)
    parser.add_argument("--run_tune", action="store_true")
    parser.add_argument("--tune_alpha",   type=float, default=1.0)
    parser.add_argument("--tune_clients", type=int,   default=5)
    parser.add_argument("--alpha",   nargs="+", type=float,
                        default=[a for a, _ in COMBINATIONS])
    parser.add_argument("--clients", nargs="+", type=int,
                        default=[c for _, c in COMBINATIONS])
    parser.add_argument("--seeds",   nargs="+", type=int, default=SEEDS)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--resume",  action="store_true",
                        help="Skip runs whose CSV already exists")
    args = parser.parse_args()

    lam = args.lam

    if args.run_tune:
        LAM_GRID = [0.01, 0.1, 0.5, 1.0, 2.0]
        print("\n" + "=" * 58)
        print("  Ditto lambda Grid Search")
        print("  Grid: " + str(LAM_GRID))
        print("=" * 58 + "\n")
        results = []
        for l in LAM_GRID:
            log = run_simulation(args.tune_alpha, args.tune_clients, 42,
                                 lam=l, max_rounds=20, save_plots=False)
            best_f1 = max(r["f1"] for r in log)
            results.append({"lam": l, "f1": best_f1})
            print("  lam=" + str(l) + "  F1=" + str(round(best_f1, 4)))
        best = max(results, key=lambda x: x["f1"])
        lam = best["lam"]
        print("\n  Best lam: " + str(lam))
        import json
        with open(os.path.join(RESULTS_DIR, "ditto_best_lam.json"), "w") as f:
            json.dump({"best_lam": lam, "results": results}, f, indent=2)
        print("  Run: python ditto_cardiomegaly.py --lam " + str(lam))
        import sys; sys.exit(0)


    combos    = list(dict.fromkeys(zip(args.alpha, args.clients)))
    combos    = sorted(combos, key=lambda x: (-x[0], x[1]))

    # Single config — run and exit
    if len(combos) == 1:
        alpha, num_clients = combos[0]
        for seed in args.seeds:
            run_name = (ALGO + "_alpha" + str(alpha) + "_c" + str(num_clients)
                        + "_seed" + str(seed))
            log_path   = os.path.join(LOGS_DIR, run_name + ".out")
            tee        = Tee(log_path)
            sys.stdout = tee
            t0  = time.time()
            log = run_simulation(alpha, num_clients, seed, lam=args.lam, dropout=args.dropout)
            elapsed = time.time() - t0
            tee.close()
            sys.stdout = tee.terminal
            best_acc = str(round(max(r["accuracy"] for r in log)*100, 2))
            best_f1  = str(round(max(r["f1"] for r in log), 4))
            print("  Done — best acc: " + best_acc + "%"
                  + "  best F1: " + best_f1
                  + "  (" + str(round(elapsed/60, 1)) + " min)")
        import sys as _sys; _sys.exit(0)

    total     = len(combos) * len(args.seeds)
    run_count = 0
    all_seed_logs: Dict[Tuple, Dict[int, List]] = {}
    summary_rows = []
    t_total = time.time()

    print("\n" + "=" * 62)
    print("  FedAvg Cardiomegaly — " + str(total) + " total runs")
    print("  Device  : " + str(device))
    print("  Rounds  : " + str(NUM_ROUNDS) + "  |  Local epochs: " + str(LOCAL_EPOCHS))
    print("  LR=" + str(LR) + "  WD=" + str(WEIGHT_DECAY)
          + "  Dropout=" + str(DROPOUT) + "  Unfreeze=" + str(UNFREEZE_DEPTH))
    print("=" * 62 + "\n")

    for alpha, num_clients in combos:
        key = (ALGO, alpha, num_clients)
        all_seed_logs[key] = {}

        for seed in args.seeds:
            run_count += 1
            run_name  = (ALGO + "_alpha" + str(alpha) + "_c" + str(num_clients)
                         + "_seed" + str(seed))
            csv_path  = os.path.join(RESULTS_DIR, run_name + "_rounds.csv")

            if args.resume and os.path.exists(csv_path):
                print("  [" + str(run_count) + "/" + str(total) + "] SKIP: " + run_name)
                all_seed_logs[key][seed] = pd.read_csv(csv_path).to_dict("records")
                continue

            log_path   = os.path.join(LOGS_DIR, run_name + ".out")
            tee        = Tee(log_path)
            sys.stdout = tee

            print("\n" + "=" * 62)
            print("  RUN " + str(run_count) + "/" + str(total) + ": " + run_name)
            print("  Time: " + time.strftime("%Y-%m-%d %H:%M:%S"))
            print("=" * 62 + "\n")

            t0      = time.time()
            log     = run_simulation(alpha, num_clients, seed, lam=args.lam, dropout=args.dropout)
            elapsed = time.time() - t0

            print("  Finished in " + str(round(elapsed / 60, 1)) + " min\n")
            tee.close()
            sys.stdout = tee.terminal

            all_seed_logs[key][seed] = log
            best_str = str(round(max(r["accuracy"] for r in log) * 100, 2))
            best_f1  = str(round(max(r["f1"] for r in log), 4))
            print("  [" + str(run_count) + "/" + str(total) + "] " + run_name
                  + " — best acc: " + best_str + "%"
                  + "  best F1: " + best_f1
                  + "  (" + str(round(elapsed / 60, 1)) + " min)")

        sd = all_seed_logs[key]
        if not sd:
            continue

        best_accs = [max(r["accuracy"] for r in sd[s]) for s in sd]
        best_f1s  = [max(r["f1"]       for r in sd[s]) for s in sd]
        lbl = LABELS.get((alpha, num_clients), "a" + str(alpha) + "_c" + str(num_clients))

        summary_rows.append({
            "config":             lbl,
            "alpha":              alpha,
            "num_clients":        num_clients,
            "mean_best_accuracy": float(np.mean(best_accs)),
            "std_best_accuracy":  float(np.std(best_accs)),
            "mean_best_f1":       float(np.mean(best_f1s)),
            "std_best_f1":        float(np.std(best_f1s)),
            "n_seeds":            len(best_accs),
        })

    # Publication table
    pub = pd.DataFrame(summary_rows)
    pub["accuracy_mean_std"] = pub.apply(
        lambda r: str(round(r["mean_best_accuracy"]*100, 2))
                  + " +/- " + str(round(r["std_best_accuracy"]*100, 2)), axis=1
    )
    pub["f1_mean_std"] = pub.apply(
        lambda r: str(round(r["mean_best_f1"], 4))
                  + " +/- " + str(round(r["std_best_f1"], 4)), axis=1
    )
    pub.to_csv(os.path.join(RESULTS_DIR, "ditto_all_runs_summary.csv"), index=False)
    pub[["config", "accuracy_mean_std", "f1_mean_std", "n_seeds"]].to_csv(
        os.path.join(RESULTS_DIR, "ditto_publication_table.csv"), index=False
    )

    # Combined plots
    print("\n" + "=" * 62)
    print("  Generating combined plots...")
    mean_logs = {}
    for key, sd in all_seed_logs.items():
        if not sd:
            continue
        frames  = [pd.DataFrame(lg) for lg in sd.values()]
        mdf     = frames[0].copy()
        for col in ["accuracy", "f1", "auc"]:
            mdf[col] = np.mean([df[col].values for df in frames], axis=0)
        mean_logs[key] = mdf

    plot_combined(mean_logs)
    plot_summary_bar(summary_rows)

    te = time.time() - t_total
    print("\n" + "=" * 62)
    print("  ALL RUNS COMPLETE — " + str(round(te / 60, 1)) + " min total")
    print("=" * 62)
    print("\n  " + "Config".ljust(18) + "Acc mean+/-std".rjust(20) + "F1 mean+/-std".rjust(18))
    print("  " + "-" * 56)
    for row in summary_rows:
        acc_str = (str(round(row["mean_best_accuracy"]*100, 2)).rjust(7)
                   + " +/- " + str(round(row["std_best_accuracy"]*100, 2)).ljust(5))
        f1_str  = (str(round(row["mean_best_f1"], 4)).rjust(6)
                   + " +/- " + str(round(row["std_best_f1"], 4)).ljust(6))
        print("  " + row["config"].ljust(18) + acc_str + "  " + f1_str)
    print("\n  Results : cardiomegaly_results/")
    print("  Plots   : cardiomegaly_plots/")
    print("  Logs    : cardiomegaly_logs/")
    print("  Publication table: cardiomegaly_results/fedavg_publication_table.csv")
