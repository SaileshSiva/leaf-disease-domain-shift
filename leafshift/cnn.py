"""CNN models, trained and scored on both test sets with one shared loop.

    python scripts/train.py configs/baseline_b.toml          # small CNN from scratch
    python scripts/train.py configs/effnet_b0_frozen.toml    # EfficientNet-B0 (torchvision)
    python scripts/train.py configs/resnet50_finetune.toml   # ResNet-50 (torchvision)

A frozen backbone gets no gradient and stays in eval mode while the head
trains, so its BatchNorm statistics keep their ImageNet values. The test sets
are never used to choose anything.

With a [field_finetune] section, training starts from the source run's best.pt
and uses the field_finetune slice for exactly max_epochs; the last epoch is kept,
and lab val F1 is only recorded.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights, efficientnet_b0, resnet50

from leafshift import augment
from leafshift.data import DEFAULT_SIZE, CachedSplit, cache_dir_for, load_cache_meta, make_loader
from leafshift.evaluate import EVAL_SPLITS, evaluate
from leafshift.run import find_source_run


class SmallCNN(nn.Module):
    def __init__(self, channels: list[int], n_classes: int, dropout: float) -> None:
        super().__init__()
        blocks, c_in = [], 3
        for c_out in channels:
            blocks += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c_in, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(m: dict, n_classes: int) -> tuple[nn.Module, str, str]:
    if m["type"] == "cnn":
        model = SmallCNN(m["channels"], n_classes, m["dropout"])
        architecture = (f"{len(m['channels'])} conv blocks {m['channels']}, global average pool, "
                        f"dropout {m['dropout']}, linear")
        return model, "Baseline B: small CNN from scratch", architecture
    init = "ImageNet weights" if m["pretrained"] else "from scratch"
    backbone = "frozen backbone" if m["freeze_backbone"] else "all layers trained"
    if m["type"] == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if m["pretrained"] else None)
        model.fc = nn.Sequential(nn.Dropout(m["dropout"]), nn.Linear(model.fc.in_features, n_classes))
        if m["freeze_backbone"]:
            model.requires_grad_(False)
            model.fc.requires_grad_(True)
        architecture = f"torchvision resnet50, head: dropout {m['dropout']}, linear to {n_classes}"
        return model, f"ResNet-50, {init}, {backbone}", architecture
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if m["pretrained"] else None)
    model.classifier = nn.Sequential(nn.Dropout(m["dropout"], inplace=True),
                                     nn.Linear(model.classifier[1].in_features, n_classes))
    if m["freeze_backbone"]:
        model.features.requires_grad_(False)
    architecture = f"torchvision efficientnet_b0, head: dropout {m['dropout']}, linear to {n_classes}"
    return model, f"EfficientNet-B0, {init}, {backbone}", architecture


def set_train_mode(model: nn.Module) -> None:
    model.train()
    for child in model.children():
        params = list(child.parameters())
        if params and not any(p.requires_grad for p in params):
            child.eval()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, optimiser, loss_fn, device) -> float:
    set_train_mode(model)
    total, n = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimiser.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimiser.step()
        total += loss.item() * len(labels)
        n += len(labels)
    return total / n


@torch.inference_mode()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    return np.concatenate([model(images.to(device)).argmax(1).cpu().numpy() for images, _ in loader])


def train_and_evaluate(cfg: dict, classes: list[str], run_dir: Path) -> dict:
    seed, m = cfg["seed"], cfg["model"]
    device = pick_device()

    size = cfg.get("image_size", DEFAULT_SIZE)
    cache_dir = cache_dir_for(size)
    if load_cache_meta(cache_dir)["size"] != size:
        raise ValueError(f"{cache_dir} does not hold {size} px images")
    aug, ff = cfg.get("augment"), cfg.get("field_finetune")
    transform = augment.build_transform(aug, cache_dir) if aug else None
    train_split = "field_finetune" if ff else "train"
    train = make_loader(train_split, batch_size=m["batch_size"], shuffle=True, seed=seed, transform=transform,
                        cache_dir=cache_dir)
    others = {s: make_loader(s, batch_size=m["batch_size"], cache_dir=cache_dir) for s in ("val", *EVAL_SPLITS)}
    y_val = others["val"].dataset.labels

    model, description, architecture = build_model(m, len(classes))
    if ff:
        source = find_source_run(ff["source"], seed)
        checkpoint = torch.load(source.pop("checkpoint"), map_location="cpu")
        if checkpoint["classes"] != classes:
            raise ValueError(f"{source['run']} was trained on a different class list")
        model.load_state_dict(checkpoint["state_dict"])
        description += f", fine-tuned on the field slice from {source['run']}"
    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params, n_trainable = sum(p.numel() for p in model.parameters()), sum(p.numel() for p in trainable)
    optimiser = torch.optim.AdamW(trainable, lr=m["lr"], weight_decay=m["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    print(f"{description}\ndevice {device}, {n_params:,} parameters ({n_trainable:,} trained), "
          f"{train_split} {len(train.dataset)}, val {len(y_val)}")
    print(f"image size: {size} px, from data/{cache_dir.name}/")
    print(f"augmentation: {augment.describe(aug) if aug else 'none'}")

    history, best = [], {"val_macro_f1": -1.0}
    print(f"\n{'epoch':>5s}{'train loss':>12s}{'val macro F1':>14s}{'seconds':>9s}")
    for epoch in range(1, m["max_epochs"] + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train, optimiser, loss_fn, device)
        val_f1 = float(f1_score(y_val, predict(model, others["val"], device), average="macro"))
        seconds = time.perf_counter() - start
        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_f1, "seconds": seconds})
        improved = not ff and val_f1 > best["val_macro_f1"]
        print(f"{epoch:>5d}{train_loss:>12.4f}{val_f1:>14.4f}{seconds:>9.0f}{'  *' if improved else ''}")
        if ff:
            continue
        if improved:
            best = {"epoch": epoch, "val_macro_f1": val_f1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= m["patience"]:
            print(f"no improvement for {m['patience']} epochs; stopping")
            break
    if ff:
        best = {"epoch": len(history), "val_macro_f1": history[-1]["val_macro_f1"],
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        print(f"kept last epoch {best['epoch']}, val macro F1 {best['val_macro_f1']:.4f}")
    else:
        print(f"best epoch {best['epoch']}, val macro F1 {best['val_macro_f1']:.4f}")

    model.load_state_dict(best["state"])
    torch.save({"state_dict": best["state"], "model": m, "classes": classes,
                "epoch": best["epoch"]}, run_dir / "best.pt")

    y_true = {s: others[s].dataset.labels for s in EVAL_SPLITS}
    y_pred = {s: predict(model, others[s], device) for s in EVAL_SPLITS}
    y_lab_train = CachedSplit("train", cache_dir=cache_dir).labels if ff else train.dataset.labels
    extra = {"field_finetune": {"source": ff["source"], **source}} if ff else {}
    return {
        "model": description,
        "architecture": architecture,
        "parameters": n_params,
        "trainable_parameters": n_trainable,
        "device": str(device),
        "seed": seed,
        "image_size": size,
        "augmentation": aug,
        "history": history,
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["val_macro_f1"],
        "epochs_run": len(history),
        **extra,
        **evaluate(y_true, y_pred, classes, y_lab_train),
    }
