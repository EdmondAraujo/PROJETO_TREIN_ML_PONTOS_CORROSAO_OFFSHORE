"""
FASE 2 — Loop de treinamento e validação da U-Net de corrosão.

Decisões metodológicas
----------------------
* **Perda combinada**: CrossEntropy ponderada (trata desbalanceamento extremo
  entre fundo e classes de falha) + Soft Dice multiclasse (otimiza diretamente
  sobreposição regional). L = CE + (1 - Dice).
* **Seleção de modelo**: maior `miou_fg` na validação — métrica de segurança,
  independente do tamanho do fundo.
* **AMP** (mixed precision) opcional para acelerar treino em GPU;
* **Early stopping** + ReduceLROnPlateau sobre a perda de validação;
* Checkpoints salvos com estado completo (retomada determinística).

Uso (a partir da raiz do repositório):
    python -m src.models.train --train-images ... --train-masks ... \
                               --val-images ... --val-masks ...
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..utils import ensure_dir, get_device, set_seed
from .dataset import CorrosionSegmentationDataset, get_train_transform, get_val_transform
from .metrics import confusion_matrix, metrics_from_confusion_matrix
from .unet import UNet


# --------------------------------------------------------------------- #
# Perda                                                                 #
# --------------------------------------------------------------------- #
class CombinedLoss(nn.Module):
    """CE ponderada + Soft Dice multiclasse."""

    def __init__(self, class_weights: Optional[list] = None) -> None:
        super().__init__()
        pesos = (
            torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        )
        self.ce = nn.CrossEntropyLoss(weight=pesos)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, target)

        probs = F.softmax(logits, dim=1)
        alvo_onehot = F.one_hot(target, num_classes=logits.shape[1])
        alvo_onehot = alvo_onehot.permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersecao = (probs * alvo_onehot).sum(dims)
        denominador = probs.sum(dims) + alvo_onehot.sum(dims)
        dice_suave = ((2 * intersecao + 1.0) / (denominador + 1.0)).mean()

        return ce + (1.0 - dice_suave)


# --------------------------------------------------------------------- #
# Épocas                                                                #
# --------------------------------------------------------------------- #
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[GradScaler],
) -> float:
    """Uma época de treino; retorna perda média ponderada pelo dataset."""
    model.train()
    perda_total = 0.0
    for imagens, mascaras in tqdm(loader, desc="Treino", leave=False):
        imagens = imagens.to(device, non_blocking=True)
        mascaras = mascaras.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with autocast(enabled=True):
                logits = model(imagens)
                perda = criterion(logits, mascaras)
            scaler.scale(perda).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imagens)
            perda = criterion(logits, mascaras)
            perda.backward()
            optimizer.step()

        perda_total += perda.item() * imagens.size(0)

    return perda_total / max(len(loader.dataset), 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 4,
) -> Tuple[float, dict]:
    """Validação: perda média + métricas acumuladas via matriz de confusão."""
    model.eval()
    perda_total = 0.0
    cm_acumulada = torch.zeros(num_classes, num_classes, dtype=torch.float32)

    for imagens, mascaras in tqdm(loader, desc="Validação", leave=False):
        imagens = imagens.to(device, non_blocking=True)
        mascaras = mascaras.to(device, non_blocking=True)

        logits = model(imagens)
        perda = criterion(logits, mascaras)
        perda_total += perda.item() * imagens.size(0)

        predicao = logits.argmax(dim=1)
        cm_acumulada += confusion_matrix(predicao, mascaras.cpu(), num_classes)

    metricas = metrics_from_confusion_matrix(cm_acumulada)
    return perda_total / max(len(loader.dataset), 1), metricas


# --------------------------------------------------------------------- #
# Rotina completa                                                       #
# --------------------------------------------------------------------- #
def fit(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device("auto")
    print(f"Dispositivo: {device}")

    # Dados ------------------------------------------------------------- #
    ds_treino = CorrosionSegmentationDataset(
        args.train_images, args.train_masks,
        transform=get_train_transform(args.image_size), image_size=args.image_size,
    )
    ds_val = CorrosionSegmentationDataset(
        args.val_images, args.val_masks,
        transform=get_val_transform(args.image_size), image_size=args.image_size,
    )
    loader_treino = DataLoader(
        ds_treino, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    loader_val = DataLoader(
        ds_val, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    print(f"Amostras — treino: {len(ds_treino)} | validação: {len(ds_val)}")

    # Modelo / otimização ------------------------------------------------ #
    model = UNet(num_classes=4).to(device)
    if getattr(args, "resume", None):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Checkpoint retomado: {args.resume} (época {ckpt.get('epoch', '?')})")

    criterion = CombinedLoss(class_weights=args.class_weights).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    scaler = GradScaler() if (args.amp and device.type == "cuda") else None

    out_dir = ensure_dir(args.out_dir)
    melhor_miou_fg = -1.0
    sem_melhora = 0

    for epoca in range(1, args.epochs + 1):
        perda_treino = train_one_epoch(
            model, loader_treino, optimizer, criterion, device, scaler
        )
        perda_val, metr = evaluate(model, loader_val, criterion, device, num_classes=4)
        scheduler.step(perda_val)

        lr_atual = optimizer.param_groups[0]["lr"]
        print(
            f"[Época {epoca:03d}] "
            f"treino={perda_treino:.4f} val={perda_val:.4f} "
            f"mIoU_fg={metr['miou_fg']:.4f} Dice={metr['dice_medio']:.4f} "
            f"lr={lr_atual:.2e}"
        )

        # Seleção + early stopping sobre miou_fg -------------------------- #
        if metr["miou_fg"] > melhor_miou_fg:
            melhor_miou_fg = metr["miou_fg"]
            sem_melhora = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoca,
                    "best_miou_fg": melhor_miou_fg,
                    "metricas_val": metr,
                },
                Path(out_dir) / "best.pt",
            )
            print(f"   -> novo melhor modelo salvo (mIoU_fg={melhor_miou_fg:.4f})")
        else:
            sem_melhora += 1
            if sem_melhora >= args.patience:
                print(f"Early stopping: {args.patience} épocas sem melhoria.")
                break

    torch.save({"model": model.state_dict(), "epoch": epoca}, Path(out_dir) / "last.pt")
    print(f"Treino concluído. Melhor mIoU_fg: {melhor_miou_fg:.4f} | artefatos em {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treino U-Net de corrosão offshore")
    p.add_argument("--train-images", required=True)
    p.add_argument("--train-masks", required=True)
    p.add_argument("--val-images", required=True)
    p.add_argument("--val-masks", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="./runs/unet_corrosion")
    p.add_argument("--resume", default=None, help="checkpoint .pt para retomar")
    p.add_argument(
        "--class-weights", nargs="+", type=float, default=[0.2, 1.0, 2.0, 3.0],
        help="pesos CE por classe [fundo, leve, moderada, crítica]",
    )
    return p.parse_args()


if __name__ == "__main__":
    fit(parse_args())
