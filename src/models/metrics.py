"""
FASE 2 — Métricas de avaliação de segmentação baseadas em matriz de confusão.

Métricas implementadas
----------------------
* IoU (Jaccard) por classe:  TP / (TP + FP + FN)
* Dice (F1 espacial):        2·TP / (2·TP + FP + FN)
* mIoU global e mIoU foreground (excluindo o fundo) — o foreground é a métrica
  primária do projeto, pois reflete a capacidade de detectar corrosão.
* Acurácia global por pixel — informativa, mas enganosa com classes
  desbalanceadas (o fundo domina), por isso nunca usada isoladamente.
"""
from __future__ import annotations

from typing import Dict

import torch


def confusion_matrix(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int = 4
) -> torch.Tensor:
    """
    Matriz de confusão [num_classes, num_classes] acumulada por lote.

    Linhas = rótulo real; colunas = predição. Rótulos inválidos são ignorados.
    """
    p = pred.detach().cpu().flatten().to(torch.long)
    t = target.detach().cpu().flatten().to(torch.long)
    valido = (t >= 0) & (t < num_classes)
    indices = num_classes * t[valido] + p[valido]
    return torch.bincount(indices, minlength=num_classes ** 2).reshape(
        num_classes, num_classes
    ).float()


def metrics_from_confusion_matrix(cm: torch.Tensor) -> Dict[str, object]:
    """Deriva IoU/Dice/acurácia a partir da matriz de confusão acumulada."""
    eps = 1e-9
    tp = cm.diagonal()
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp

    iou = (tp / (tp + fp + fn + eps)).numpy()
    dice = (2 * tp / (2 * tp + fp + fn + eps)).numpy()
    acuracia = float((tp.sum() / cm.sum()).item())

    return {
        "iou_por_classe": [round(float(v), 4) for v in iou],
        "dice_por_classe": [round(float(v), 4) for v in dice],
        "miou": round(float(iou.mean()), 4),
        "miou_fg": round(float(iou[1:].mean()), 4),      # métrica de seleção
        "dice_medio": round(float(dice.mean()), 4),
        "acuracia_global": round(acuracia, 6),
    }
