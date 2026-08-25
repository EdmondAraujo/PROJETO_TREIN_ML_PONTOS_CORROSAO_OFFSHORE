"""
FASE 3 — Extração de embeddings da penúltima camada da rede neural.

Conceito
--------
Uma CNN treinada aprende representações hierárquicas: camadas iniciais capturam
bordas/texturas, camadas intermediárias padrões (crosta, crateras) e as finais
semântica de alto nível. O vetor resultante do *global average pooling* após o
último bloco convolucional (penúltima camada, antes do classificador linear)
é um **embedding de 2048 dimensões** que resume o padrão visual da corrosão.

Com normalização L2, a **similaridade de cosseno** entre dois embeddings mede a
proximidade visual entre inspeções — habilitando Case-Based Reasoning: comparar
a nova inspeção contra casos históricos validados por engenheiros humanos.

Uso
---
* Sem checkpoint: backbone ResNet50 pré-treinado no ImageNet (features genéricas,
  úteis em zero-shot/PoC).
* Com checkpoint: ResNet50 fine-tunada para as 3 severidades — features
  especializadas em corrosão + cabeça capaz de predizer probabilidades.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision


class CorrosionEmbedder:
    """
    Extrator de embeddings (e classificador de severidade opcional).

    Parâmetros
    ----------
    checkpoint_path : str | Path | None
        Checkpoint com state_dict contendo 'fc.weight' (ResNet50 fine-tunada).
        Se vazio, usa pesos ImageNet e marca a cabeça como NÃO treinada.
    device : str
        'auto', 'cuda' ou 'cpu'.
    pretrained_backbone : bool
        Usar pesos ImageNet quando não houver checkpoint.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: str = "auto",
        pretrained_backbone: bool = True,
    ) -> None:
        from ..utils import get_device  # import tardio evita ciclo em scripts

        self.device = get_device(device)
        self.trained_head = False

        if checkpoint_path:
            sd = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            num_classes = int(sd["fc.weight"].shape[0])
            rede = torchvision.models.resnet50(num_classes=num_classes)
            rede.load_state_dict(sd)
            self.trained_head = True
        else:
            weights = None
            if pretrained_backbone:
                try:
                    from torchvision.models import ResNet50_Weights

                    weights = ResNet50_Weights.IMAGENET1K_V2
                except ImportError:  # torchvision legado
                    weights = True
            rede = torchvision.models.resnet50(weights=weights)

        # Penúltima camada = saída do avgpool (2048-d). fc guardado à parte.
        self.feature_dim: int = rede.fc.in_features
        self.head: Optional[nn.Linear] = rede.fc.to(self.device)
        self.backbone = nn.Sequential(*list(rede.children())[:-1])
        self.backbone.to(self.device).eval()

    # ------------------------------------------------------------------ #
    def _l2_normalizar(self, feats: torch.Tensor) -> torch.Tensor:
        """Normalização L2 -> similaridade de cosseno vira produto escalar."""
        return feats / (feats.norm(dim=1, keepdim=True) + 1e-12)

    @torch.no_grad()
    def embed_batch(self, x: torch.Tensor) -> np.ndarray:
        """
        Extrai embeddings L2-normalizados.

        x : tensor [N, 3, H, W] já normalizado (ImageNet), ex.: saída da Fase 1.
        Retorna ndarray float32 [N, feature_dim].
        """
        feats = self.backbone(x.to(self.device)).flatten(1)
        return self._l2_normalizar(feats).cpu().numpy().astype(np.float32)

    def embed_arrays(
        self, imagens_bgr: List[np.ndarray], preprocessor
    ) -> np.ndarray:
        """Conveniência: lista de imagens BGR uint8 -> embeddings."""
        tensores = [preprocessor.resize_normalize(img) for img in imagens_bgr]
        return self.embed_batch(torch.from_numpy(np.stack(tensores)))

    @torch.no_grad()
    def predict_severity(self, x: torch.Tensor) -> np.ndarray:
        """
        Probabilidades das severidades via cabeça fine-tunada [N, num_classes].

        Requer checkpoint treinado; caso contrário levanta RuntimeError —
        decisões de alerta jamais devem usar pesos aleatórios.
        """
        if not self.trained_head or self.head is None:
            raise RuntimeError(
                "Cabeça de classificação não treinada: forneça um checkpoint "
                "(fine-tuning ResNet50 nas classes leve/moderada/crítica)."
            )
        feats = self.backbone(x.to(self.device)).flatten(1)
        logits = self.head(feats)
        return torch.softmax(logits, dim=1).cpu().numpy()
