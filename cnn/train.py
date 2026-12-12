"""Small from-scratch CNN on BloodMNIST (28x28, 8 classes).

Official train/val/test splits. Val is used only for early stopping
(best-val-loss checkpoint); the LR schedule is a fixed cosine that never
looks at val. Test is touched exactly once at the end.
"""
import copy
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from medmnist import BloodMNIST
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.evaluate import report  # noqa: E402

SEED = 0
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 40
PATIENCE = 8
NAME = "cnn_scratch"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(split):
    ds = BloodMNIST(split=split, size=28, download=True)
    x = torch.from_numpy(ds.imgs).float().div(255.0).permute(0, 3, 1, 2)  # N,3,28,28
    y = torch.from_numpy(ds.labels.squeeze(1)).long()
    return x, y


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    def __init__(self, n_classes=8):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), nn.MaxPool2d(2),    # 14x14
            conv_block(32, 64), nn.MaxPool2d(2),   # 7x7
            conv_block(64, 128),                   # 7x7
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


def augment(x):
    # Blood-cell images have no canonical orientation: random flips + 90° rotations.
    if random.random() < 0.5:
        x = x.flip(3)
    if random.random() < 0.5:
        x = x.flip(2)
    k = random.randint(0, 3)
    return torch.rot90(x, k, dims=(2, 3)) if k else x


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    losses, probs, ys = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        losses.append(F.cross_entropy(logits, yb, reduction="sum").item())
        probs.append(logits.softmax(1).cpu())
        ys.append(yb.cpu())
    n = sum(len(y) for y in ys)
    return sum(losses) / n, torch.cat(probs).numpy(), torch.cat(ys).numpy()


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (xtr, ytr), (xva, yva), (xte, yte) = (load_split(s) for s in ("train", "val", "test"))
    mean = xtr.mean(dim=(0, 2, 3), keepdim=True)  # normalisation stats from train only
    std = xtr.std(dim=(0, 2, 3), keepdim=True)
    xtr, xva, xte = ((x - mean) / std for x in (xtr, xva, xte))

    train_loader = DataLoader(TensorDataset(xtr, ytr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(xva, yva), batch_size=512)
    test_loader = DataLoader(TensorDataset(xte, yte), batch_size=512)

    model = SmallCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 500_000, n_params
    print(f"params: {n_params:,}  train/val/test: {len(ytr)}/{len(yva)}/{len(yte)}  device: {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Fixed schedule (independent of val) so val is used for early stopping only.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)

    Path("logs").mkdir(exist_ok=True)
    log_path = Path("logs") / f"{NAME}.csv"
    with log_path.open("w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_acc", "lr", "seconds"])

    best_val, best_state, bad_epochs = float("inf"), None, 0
    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = augment(xb.to(device)), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        train_loss = total / n

        val_loss, val_prob, val_y = predict(model, val_loader, device)
        val_acc = float((val_prob.argmax(1) == val_y).mean())
        lr = opt.param_groups[0]["lr"]  # lr used for this epoch
        sched.step()
        elapsed = time.perf_counter() - t0
        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{val_acc:.4f}", lr, f"{elapsed:.1f}"])
        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  val_acc {val_acc:.4f}  lr {lr:.1e}")

        if val_loss < best_val:
            best_val, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"early stop at epoch {epoch} (best val loss {best_val:.4f})")
                break
    train_seconds = time.perf_counter() - t0

    model.load_state_dict(best_state)
    _, test_prob, test_y = predict(model, test_loader, device)
    report(NAME, test_y, test_prob, train_seconds, n_params)


if __name__ == "__main__":
    main()
