"""
FASE 1 — Pré-processamento de imagens adquiridas em ambientes offshore.

Problema físico
---------------
Imagens capturadas em plataformas marítimas apresentam três degradações dominantes:

1. **Névoa salina / bruma** — espalhamento atmosférico (modelo single-scattering):
   I(x) = J(x)·t(x) + A·(1 - t(x)), onde t é a transmissão e A a luz atmosférica.
   Resultado: contraste reduzido e véu azulado-esverdeado.
2. **Iluminação não controlada** — sol rasante, sombras de superestrutura e
   reflexos especulares da água geram dinâmica extrema entre regiões.
3. **Ruído de sensor/compressão** — frames de vídeo (H.264) e sensores pequenos
   produzem ruído granular que compete com a textura fina do *pitting*.

Pipeline implementado (ordem justificada)
------------------------------------------
1. White balance gray-world      -> corrige dominância espectral do ambiente;
2. Remoção de haze (Dark Channel Prior, opcional) -> He et al., TPAMI 2011;
3. Filtragem bilateral           -> denoise preservando bordas/textura de ferrugem;
4. CLAHE no canal L (espaço LAB) -> realce local adaptativo sem amplificar crominância;
5. Redimensionamento + normalização ImageNet -> entrada padrão para CNNs pré-treinadas.

Saída dupla por imagem:
  * ``tensor`` — CHW float32 normalizado (entrada das redes das Fases 2/3);
  * ``visual`` — uint8 BGR realçada (auditoria humana / dashboards).
"""
from __future__ import annotations

from typing import Dict, Tuple, Union

import cv2
import numpy as np

from ..utils import IMAGENET_MEAN, IMAGENET_STD


class MarineImagePreprocessor:
    """
    Pipeline de pré-processamento para imagens de inspeção offshore.

    Parâmetros
    ----------
    target_size : Tuple[int, int]
        Dimensão final (largura, altura). Deve ser múltipla de 16 para U-Net.
    clahe_clip_limit : float
        Limite de clipe da CLAHE (2.0–4.0 típico). Valores altos amplificam
        contraste local — útil para textura de ferrugem, arriscado com ruído.
    clahe_grid_size : int
        Tamanho da grade de tiles da CLAHE (8x8 padrão).
    denoise_method : str
        'bilateral' (padrão; preserva bordas) ou 'gaussian' (mais rápido).
    apply_white_balance : bool
        Ativa correção gray-world.
    apply_haze_removal : bool
        Ativa remoção de névoa via Dark Channel Prior (custoso; usar quando
        houver bruma salina visível).
    omega, t0 : float
        Parâmetros do DCP: força da remoção (0–1) e piso de transmissão.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (512, 512),
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: int = 8,
        denoise_method: str = "bilateral",
        apply_white_balance: bool = True,
        apply_haze_removal: bool = False,
        omega: float = 0.95,
        t0: float = 0.10,
    ) -> None:
        self.target_size = tuple(target_size)
        self.denoise_method = denoise_method.lower()
        self.apply_white_balance = apply_white_balance
        self.apply_haze_removal = apply_haze_removal
        self.omega = float(omega)
        self.t0 = float(t0)
        self.clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip_limit),
            tileGridSize=(int(clahe_grid_size), int(clahe_grid_size)),
        )

    # ------------------------------------------------------------------ #
    # 1) White balance — Gray World                                      #
    # ------------------------------------------------------------------ #
    @staticmethod
    def gray_world_white_balance(image_bgr: np.ndarray) -> np.ndarray:
        """
        Igualiza as médias dos canais B/G/R à média global (hipótese gray-world:
        a cena média é acinzentada). Corrige a dominância azul-esverdeada marinha.
        """
        img = image_bgr.astype(np.float32)
        medias_canais = img.reshape(-1, 3).mean(axis=0)
        media_global = medias_canais.mean()
        ganhos = media_global / (medias_canais + 1e-6)
        img *= ganhos[None, None, :]
        return np.clip(img, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ #
    # 2) Remoção de névoa — Dark Channel Prior (simplificado)            #
    # ------------------------------------------------------------------ #
    def remove_haze(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Implementação compacta do Dark Channel Prior (He et al., 2011):
          dark(x) = min_c min_{y em Ω(x)} I_c(y)
          t(x)    = 1 - ω · dark(x)/A ;  J(x) = (I(x)-A)/max(t, t0) + A
        Observação: usa erosão retangular como aproximação do patch mínimo e
        omite refinamento por guided filter (suficiente para PoC).
        """
        img = image_bgr.astype(np.float32) / 255.0
        canal_escuro = img.min(axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        canal_escuro = cv2.erode(canal_escuro, kernel)

        # Luz atmosférica A: média dos pixels mais brilhantes do canal escuro (0.1%)
        flat = canal_escuro.flatten()
        n_top = max(int(flat.size * 0.001), 1)
        idx_top = np.argsort(flat)[-n_top:]
        A = img.reshape(-1, 3)[idx_top].mean(axis=0)

        transmissao = 1.0 - self.omega * ((img / (A[None, None, :] + 1e-6)).min(axis=2))
        transmissao = np.clip(transmissao, self.t0, 1.0)[..., None]

        restaurada = (img - A[None, None, :]) / transmissao + A[None, None, :]
        return np.clip(restaurada * 255.0, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ #
    # 3) Filtragem de ruído                                              #
    # ------------------------------------------------------------------ #
    def remove_noise(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Denoise preservando texturas discriminativas de corrosão.

        * **Bilateral**: média ponderada por similaridade espacial E intensidade —
          suaviza grãos mantendo bordas de descamação e crateras de pitting.
        * **Gaussiano**: isotrópico, mais rápido, mas borra microtexturas
          (usar apenas quando latência for crítica).
        """
        if self.denoise_method == "bilateral":
            return cv2.bilateralFilter(image_bgr, d=9, sigmaColor=75, sigmaSpace=75)
        return cv2.GaussianBlur(image_bgr, ksize=(5, 5), sigmaX=1.2)

    # ------------------------------------------------------------------ #
    # 4) Realce de contraste — CLAHE no canal L                          #
    # ------------------------------------------------------------------ #
    def enhance_contrast(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Aplica CLAHE exclusivamente ao canal L (luminância) do espaço LAB.
        Operar apenas na luminância evita saturação/distorção de cor — a cor
        (canais A/B) é pista diagnóstica chave entre oxidação superficial e
        crosta avançada.
        """
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_canal, a_canal, b_canal = cv2.split(lab)
        l_realcado = self.clahe.apply(l_canal)
        lab_realcado = cv2.merge((l_realcado, a_canal, b_canal))
        return cv2.cvtColor(lab_realcado, cv2.COLOR_LAB2BGR)

    # ------------------------------------------------------------------ #
    # Pipeline de realce (etapas 1–4 encadeadas)                         #
    # ------------------------------------------------------------------ #
    def enhance(self, image_bgr: np.ndarray) -> np.ndarray:
        """Executa WB -> (haze) -> denoise -> CLAHE sobre uma imagem BGR uint8."""
        img = image_bgr.copy()
        if self.apply_white_balance:
            img = self.gray_world_white_balance(img)
        if self.apply_haze_removal:
            img = self.remove_haze(img)
        img = self.remove_noise(img)
        img = self.enhance_contrast(img)
        return img

    # ------------------------------------------------------------------ #
    # 5) Redimensionamento + normalização                                #
    # ------------------------------------------------------------------ #
    def resize_normalize(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Redimensiona (INTER_AREA reduz aliasing em reduções de escala) e
        normaliza para o domínio ImageNet, retornando tensor CHW float32.
        """
        redim = cv2.resize(
            image_bgr,
            (self.target_size[0], self.target_size[1]),
            interpolation=cv2.INTER_AREA,
        )
        x = redim.astype(np.float32) / 255.0
        media = np.array(IMAGENET_MEAN, dtype=np.float32)[None, None, :]
        desvio = np.array(IMAGENET_STD, dtype=np.float32)[None, None, :]
        x = (x - media) / desvio
        return np.ascontiguousarray(x.transpose(2, 0, 1))  # HWC -> CHW

    # ------------------------------------------------------------------ #
    # API de alto nível                                                  #
    # ------------------------------------------------------------------ #
    def process(self, image_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Pipeline completo. Retorna dict com:
          'visual' -> imagem BGR uint8 realçada (auditoria);
          'tensor' -> CHW float32 normalizado (entrada das redes).
        """
        realcada = self.enhance(image_bgr)
        return {
            "visual": realcada,
            "tensor": self.resize_normalize(realcada),
        }

    def process_video_frame(
        self, frame: np.ndarray, frame_step: int = 1, counter: int = 0
    ) -> Union[Dict[str, np.ndarray], None]:
        """
        Ponto de extensão para ingestão de vídeo: permite subamostragem
        (processar 1 a cada `frame_step` frames) para controlar custo
        computacional em rotinas contínuas de inspeção.
        """
        if counter % frame_step != 0:
            return None
        return self.process(frame)
