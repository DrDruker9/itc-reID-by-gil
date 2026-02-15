"""
Train CLIP-SENet. Usage: python scripts/train.py --config configs/clip_senet.yaml
"""
import argparse
import math
import yaml
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clip_senet.model import CLIPSENet
from clip_senet.losses import CLIPSENetLoss
from clip_senet.data import build_veri776_loaders


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_warmup_cosine_scheduler(
    optimizer,
    warmup_epochs: int,
    total_epochs: int,
    min_lr_ratio: float = 0.01,
):
    """
    Linear warmup from lr/100 to lr over warmup_epochs,
    then cosine annealing to min_lr_ratio * lr.
    Paper ref.: Section IV-B — "linear warmup for 10 epochs then cosine annealing".
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            # Linear warmup: from min_lr_ratio to 1.0
            return min_lr_ratio + (1.0 - min_lr_ratio) * epoch / max(warmup_epochs, 1)
        else:
            # Cosine annealing
            progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/clip_senet.yaml")
    parser.add_argument("--data_root", default=None, help="Override data.root")
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup-epochs", type=int, default=10, help="Warmup epochs (paper: 10)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_root = args.data_root or cfg["data"]["root"]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_loader, _, _, num_classes = build_veri776_loaders(
        root=data_root,
        image_size=tuple(cfg["data"]["image_size"]),
        num_ids_per_batch=cfg["train"]["num_ids_per_batch"],
        num_instances=cfg["train"]["num_instances"],
        num_workers=cfg["data"].get("num_workers", 4),
    )
    m_cfg = cfg["model"]
    m_cfg["num_classes"] = num_classes
    model = CLIPSENet(**m_cfg).to(device)

    # Freeze CLIP encoder if present (paper: SEM params are fixed)
    if hasattr(model, 'sem') and hasattr(model.sem, 'encoder'):
        encoder = model.sem.encoder
        if not isinstance(encoder, nn.Linear):
            for p in encoder.parameters():
                p.requires_grad = False
            n_frozen = sum(p.numel() for p in encoder.parameters()) / 1e6
            print(f"[Train] Froze CLIP encoder: {n_frozen:.1f}M params")

    criterion = CLIPSENetLoss(
        ce_smoothing=cfg["loss"]["ce_smoothing"],
        supcon_temperature=cfg["loss"]["supcon_temperature"],
    )

    # Only optimise trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(trainable_params, lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    epochs = args.epochs or cfg["train"]["epochs"]
    warmup_epochs = args.warmup_epochs
    scheduler = build_warmup_cosine_scheduler(opt, warmup_epochs, epochs)

    print(f"[Train] {epochs} epochs, warmup={warmup_epochs}, lr={cfg['train']['lr']}")
    print(f"[Train] Trainable params: {sum(p.numel() for p in trainable_params)/1e6:.1f}M")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()
            logits, feats = model(images, return_feats=True)
            loss, l_ce, l_sup = criterion(logits, feats, labels)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        lr_now = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1}/{epochs} loss={avg_loss:.4f} lr={lr_now:.6f}")
        if (epoch + 1) % 8 == 0 or (epoch + 1) == epochs:
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "num_classes": num_classes,
                "config": cfg,
            }, save_dir / "last.pth")

    # Final save
    torch.save({
        "epoch": epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "num_classes": num_classes,
        "config": cfg,
    }, save_dir / "clip_senet_veri776.pth")
    print(f"Done. Saved to {save_dir}/clip_senet_veri776.pth")


if __name__ == "__main__":
    main()
