"""Pretrained timm resnet18 fine-tuned on BloodMNIST (64x64, 8 classes).

Official train/val/test splits. Phase 1 (FREEZE_EPOCHS): backbone frozen
(weights and BatchNorm stats), only the new classifier head trains.
Phase 2: everything unfrozen, backbone at a lower LR than the head.
Val is used only for early stopping (best-val-loss checkpoint); test is
touched exactly once at the end.
"""
import copy
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from medmnist import BloodMNIST
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.evaluate import report  # noqa: E402

SEED = 0
SIZE = 64
BATCH_SIZE = 128
FREEZE_EPOCHS = 2
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 40
PATIENCE = 6
NAME = "resnet18_transfer"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(split):
    ds = BloodMNIST(split=split, size=SIZE, download=True)
    x = torch.from_numpy(ds.imgs).float().div(255.0).permute(0, 3, 1, 2)  # N,3,64,64
    y = torch.from_numpy(ds.labels.squeeze(1)).long()
    return x, y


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


def set_backbone_trainable(model, trainable):
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = timm.create_model("resnet18", pretrained=True, num_classes=8).to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)  # ImageNet stats, matching the pretraining
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)

    (xtr, ytr), (xva, yva), (xte, yte) = (load_split(s) for s in ("train", "val", "test"))
    xtr, xva, xte = ((x - mean) / std for x in (xtr, xva, xte))

    train_loader = DataLoader(TensorDataset(xtr, ytr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(xva, yva), batch_size=512)
    test_loader = DataLoader(TensorDataset(xte, yte), batch_size=512)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}  train/val/test: {len(ytr)}/{len(yva)}/{len(yte)}  device: {device}")

    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    Path("logs").mkdir(exist_ok=True)
    log_path = Path("logs") / f"{NAME}.csv"
    with log_path.open("w", newline="") as f:
        csv.writer(f).writerow(["epoch", "phase", "train_loss", "val_loss", "val_acc", "lr_head", "lr_backbone", "seconds"])

    set_backbone_trainable(model, False)
    opt = torch.optim.AdamW(head_params, lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    sched = None

    best_val, best_state, bad_epochs = float("inf"), None, 0
    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        frozen = epoch <= FREEZE_EPOCHS
        if epoch == FREEZE_EPOCHS + 1:
            set_backbone_trainable(model, True)
            opt = torch.optim.AdamW(
                [{"params": backbone_params, "lr": BACKBONE_LR}, {"params": head_params, "lr": HEAD_LR}],
                weight_decay=WEIGHT_DECAY,
            )
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
            bad_epochs = 0  # patience counts from the unfreeze
            print("-- backbone unfrozen")

        model.train()
        if frozen:
            model.eval()  # keep pretrained BatchNorm running stats fixed
            model.get_classifier().train()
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
        if sched is not None:
            sched.step(val_loss)
        lr_head = opt.param_groups[-1]["lr"]
        lr_bb = 0.0 if frozen else opt.param_groups[0]["lr"]
        elapsed = time.perf_counter() - t0
        phase = "frozen" if frozen else "full"
        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow([epoch, phase, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{val_acc:.4f}", lr_head, lr_bb, f"{elapsed:.1f}"])
        print(f"epoch {epoch:3d} [{phase}]  train {train_loss:.4f}  val {val_loss:.4f}  val_acc {val_acc:.4f}  "
              f"lr {lr_head:.1e}/{lr_bb:.1e}  {elapsed:.0f}s", flush=True)

        if val_loss < best_val:
            best_val, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        elif not frozen:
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
