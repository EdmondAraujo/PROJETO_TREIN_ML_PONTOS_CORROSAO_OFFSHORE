"""
FASE 2 — Dataset customizado para segmentação de corrosão.

Formato dos dados
-----------------
* Imagens: JPG/PNG coloridas (convertidas para RGB).
* Máscaras: PNG 8-bit em tons de cinza com rótulos por pixel:
      0 = fundo (metal íntegro / pintura saudável)
      1 = corrosão LEVE     (oxidação superficial)
      2 = corrosão MODERADA (descamação / pitting incipiente)
      3 = corrosão CRÍTICA  (perda de seção estrutural)

O pareamento imagem<->máscara é feito pelo *stem* do arquivo
(ex.: ``PLAT-A_0142.jpg`` <-> ``PLAT-A_0142.png``).

Aumento de dados: apenas no treino. Transformações geométricas usam
interpolação nearest na máscara automaticamente (albumentations), preservando
rótulos discretos.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from ..utils import IMAGENET_MEAN, IMAGENET_STD

NUM_CLASSES = 4
CLASS_LABELS: Dict[int, str] = {
    0: "fundo",
    1: "corrosao_leve",
    2: "corrosao_moderada",
    3: "corrosao_critica",
}

_EXTENSOES_IMAGEM = (".jpg", ".jpeg", ".png")
_EXTENSOES_MASCARA = (".png",)


def get_train_transform(size: int = 512) -> A.Compose:
    """Aumento de dados fotométrico+geométrico simulando variabilidade offshore."""
    return A.Compose(
        [
            A.Resize(size, size),
            A.Affine(
                translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                scale=(0.90, 1.10),
                rotate=(-15, 15),
                p=0.5,
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            # Variações de câmera/clima: sol rasante, sombra, névoa salina
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15,
                                 val_shift_limit=10, p=0.3),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transform(size: int = 512) -> A.Compose:
    """Transformação determinística de validação/teste."""
    return A.Compose(
        [
            A.Resize(size, size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def _listar_por_stem(diretorio: Path, extensoes: Tuple[str, ...]) -> set:
    return {p.stem for p in diretorio.iterdir() if p.suffix.lower() in extensoes}


class CorrosionSegmentationDataset(Dataset):
    """
    Dataset de segmentação multi-classe (fundo + 3 severidades de corrosão).

    Retorna tupla ``(imagem_tensor_float [3,H,W], mascara_longa [H,W])``.
    """

    def __init__(
        self,
        images_dir: str | Path,
        masks_dir: str | Path,
        transform: Optional[A.Compose] = None,
        image_size: int = 512,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        if not self.images_dir.is_dir() or not self.masks_dir.is_dir():
            raise FileNotFoundError(
                f"Diretórios inválidos: '{self.images_dir}' e/ou '{self.masks_dir}'."
            )

        stems_img = _listar_por_stem(self.images_dir, _EXTENSOES_IMAGEM)
        stems_msk = _listar_por_stem(self.masks_dir, _EXTENSOES_MASCARA)
        self.stems: List[str] = sorted(stems_img & stems_msk)

        if not self.stems:
            raise FileNotFoundError(
                "Nenhum par imagem/máscara encontrado — verifique os stems dos arquivos."
            )

        self.transform = transform if transform is not None else get_val_transform(image_size)

    def __len__(self) -> int:
        return len(self.stems)

    @staticmethod
    def _localizar(diretorio: Path, stem: str) -> Path:
        for ext in (".jpg", ".jpeg", ".png"):
            candidato = diretorio / f"{stem}{ext}"
            if candidato.exists():
                return candidato
        raise FileNotFoundError(f"Arquivo '{stem}' não localizado em '{diretorio}'.")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        stem = self.stems[idx]

        # albumentations espera RGB; máscara lida como escala de cinza
        img = cv2.imread(str(self._localizar(self.images_dir, stem)), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(
            str(self._localizar(self.masks_dir, stem)), cv2.IMREAD_GRAYSCALE
        )

        aumentado = self.transform(image=img, mask=mask)
        return aumentado["image"].float(), aumentado["mask"].long()
