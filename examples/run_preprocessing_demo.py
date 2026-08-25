"""
Demonstração da FASE 1 — pré-processamento offshore com OpenCV.

Gera uma imagem sintética simulando condições marítimas adversas
(base de aço + manchas de ferrugem + névoa azulado-esverdeada + ruído +
reflexo especular), aplica o pipeline completo e salva um comparativo lado a
lado em outputs/preprocessing_demo.png.

Execução (raiz do repositório): python examples/run_preprocessing_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.preprocessing import MarineImagePreprocessor
from src.utils import ensure_dir, set_seed


def gerar_imagem_sintetica_offshore(h: int = 512, w: int = 512, seed: int = 42) -> np.ndarray:
    """Sintetiza uma cena offshore adversa para validar o pipeline óptico."""
    rng = np.random.default_rng(seed)

    # 1) Base de aço pintado cinza-escuro
    img = np.full((h, w, 3), (110, 115, 120), dtype=np.uint8)
    textura = rng.normal(0, 6, size=(h, w, 1)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + textura, 0, 255).astype(np.uint8)

    # 2) Manchas de corrosão (ferrugem em tons laranja/marrom — BGR)
    for _ in range(28):
        centro = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        eixo = (int(rng.integers(12, 70)), int(rng.integers(10, 55)))
        cor = tuple(int(c) for c in rng.choice(
            [(40, 90, 150), (35, 75, 130), (50, 100, 160), (30, 60, 110)]))
        angulo = int(rng.integers(0, 180))
        cv2.ellipse(img, centro, eixo, angulo, 0, 360, cor, -1)

    # 3) Ruído granular (sensor/JPEG)
    ruido = rng.normal(0, 9, size=img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + ruido, 0, 255).astype(np.uint8)

    # 4) Névoa salina: véu azul-esverdeado crescente com a altura
    veil = np.zeros_like(img, dtype=np.float32)
    veil[..., 0] = 70.0   # B alto (azulado)
    veil[..., 1] = 62.0   # G
    veil[..., 2] = 48.0   # R menor -> dominância fria típica marítima
    gradiente = np.linspace(0.15, 0.45, h, dtype=np.float32)[:, None, None]
    img = (img * (1.0 - gradiente) + veil * gradiente).astype(np.uint8)

    # 5) Reflexo especular da água (faixa clara diagonal)
    for i in range(h):
        x_centro = int(w * 0.7 + 40 * np.sin(i / 18.0))
        cv2.line(img, (x_centro, i), (x_centro + 26, i), (215, 225, 235), 1)

    return img


def main() -> None:
    set_seed(42)
    saida_dir = ensure_dir("./outputs")

    original = gerar_imagem_sintetica_offshore()
    prep = MarineImagePreprocessor(target_size=(512, 512))

    realcada = prep.enhance(original)          # pipeline visual (WB->denoise->CLAHE)
    tensor = prep.resize_normalize(realcada)   # tensor pronto para as redes

    print(f"Tensor de entrada das redes: shape={tensor.shape}, "
          f"dtype={tensor.dtype}, média={tensor.mean():.3f}, std={tensor.std():.3f}")

    comparativo = np.hstack([original, realcada])
    caminho = Path(saida_dir) / "preprocessing_demo.png"
    cv2.imwrite(str(caminho), comparativo)
    print(f"Comparativo salvo em: {caminho} (esquerda=original, direita=realçada)")


if __name__ == "__main__":
    main()
