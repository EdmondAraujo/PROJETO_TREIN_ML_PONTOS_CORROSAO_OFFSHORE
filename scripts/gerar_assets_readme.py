"""
Gera as figuras oficiais do README (docs/assets/) a partir de execuções reais
das fases do sistema — assets reprodutíveis, não mockups manuais.

Assets produzidos:
  fase1_preprocessamento.png  — original vs. pipeline OpenCV (execução real);
  fase2_arquitetura_unet.png  — diagrama da arquitetura implementada;
  fase3_busca_vetorial.png    — busca kNN cosseno (ChromaDB real; fallback NumPy);
  fase4_alertas.png           — saída do motor de regras sobre os 3 cenários.

Execução (raiz): python scripts/gerar_assets_readme.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.preprocessing import MarineImagePreprocessor
from src.utils import ensure_dir

ASSETS = ensure_dir(RAIZ / "docs" / "assets")

CORES_ALERTA = {"VERDE": "#27ae60", "AMARELO": "#f39c12", "VERMELHO": "#c0392b"}


# --------------------------------------------------------------------------- #
# FASE 1 — comparativo original x pipeline                                    #
# --------------------------------------------------------------------------- #
def _rotular(img: np.ndarray, texto: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (25, 25, 25), -1)
    cv2.putText(img, texto, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def gerar_fase1() -> Path:
    """Reexecuta o pipeline óptico real sobre a cena offshore sintética."""
    from examples.run_preprocessing_demo import gerar_imagem_sintetica_offshore

    prep = MarineImagePreprocessor(target_size=(512, 512))
    original = gerar_imagem_sintetica_offshore()
    realcada = prep.enhance(original)

    esquerda = _rotular(original.copy(), "ORIGINAL: névoa salina + reflexo + ruído")
    direita = _rotular(realcada.copy(), "POS-PIPELINE: gray-world WB + bilateral + CLAHE")
    cv2.imwrite(str(ASSETS / "fase1_preprocessamento.png"),
                np.hstack([esquerda, direita]))
    return ASSETS / "fase1_preprocessamento.png"


# --------------------------------------------------------------------------- #
# FASE 2 — diagrama da U-Net implementada                                     #
# --------------------------------------------------------------------------- #
def gerar_fase2() -> Path:
    figura, eixo = plt.subplots(figsize=(11.5, 7), dpi=130)
    eixo.set_xlim(0, 10)
    eixo.set_ylim(0, 10)
    eixo.axis("off")
    figura.patch.set_facecolor("white")

    def caixa(x, y, w, h, titulo, subtitulo="", cor="#d6eaf8", borda="#2874a6"):
        eixo.add_patch(FancyBboxPatch((x, y), w, h,
                                      boxstyle="round,pad=0.06",
                                      facecolor=cor, edgecolor=borda, linewidth=1.4))
        eixo.text(x + w / 2, y + h * 0.62, titulo, ha="center", va="center",
                  fontsize=9.5, fontweight="bold", color="#1b2631")
        if subtitulo:
            eixo.text(x + w / 2, y + h * 0.28, subtitulo, ha="center", va="center",
                      fontsize=7.6, color="#566573")

    def seta(x1, y1, x2, y2, estilo="-|>", cor="#2874a6", traco="-"):
        eixo.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=estilo,
                                       mutation_scale=14, color=cor,
                                       linestyle=traco, linewidth=1.4))

    niveis = [
        ("64", "#d6eaf8"), ("128", "#aed6f1"), ("256", "#85c1e9"),
        ("512", "#5dade2"),
    ]

    # Encoder (descida)
    ys_encoder = [8.4, 6.6, 4.8, 3.0]
    for (canais, cor), y in zip(niveis, ys_encoder):
        caixa(0.5, y, 1.7, 1.15, f"{canais}", "DoubleConv", cor)
    for i in range(len(ys_encoder) - 1):
        seta(1.35, ys_encoder[i], 1.35, ys_encoder[i + 1] + 1.15)

    # Gargalo
    caixa(4.15, 0.9, 1.7, 1.15, "1024", "gargalo", "#f5b7b1", "#c0392b")
    seta(2.2, ys_encoder[-1], 4.15, 1.75)

    # Decoder (subida) — espelhado
    ys_decoder = list(reversed(ys_encoder))
    for (canais, cor), y in zip(reversed(niveis), ys_decoder):
        caixa(7.8, y, 1.7, 1.15, f"{canais}", "Up+skip", cor)
    for i in range(len(ys_decoder) - 1):
        seta(8.65, ys_decoder[i], 8.65, ys_decoder[i + 1] + 1.15, "-|>")
    seta(5.85, 1.75, 7.8, ys_decoder[0])

    # Skip connections
    for ye, yd in zip(ys_encoder, ys_decoder):
        seta(2.2, ye + 0.57, 7.8, yd + 0.57, "-|>", "#7d3c98", "--")

    # Cabeça de saída com as 4 classes
    saida_y = ys_decoder[0] + 1.5
    caixa(7.55, saida_y, 2.2, 0.95, "Conv1x1 -> 4 canais", "", "#d5f5e3", "#1e8449")
    seta(8.65, ys_decoder[0] + 1.15, 8.65, saida_y)
    classes = [("fundo", "#aab7b8"), ("leve", "#f1c40f"),
               ("moderada", "#e67e22"), ("crítica", "#c0392b")]
    for i, (nome, cor) in enumerate(classes):
        eixo.add_patch(FancyBboxPatch((4.0 + i * 0.62, saida_y + 0.05), 0.18, 0.35,
                                      boxstyle="round,pad=0.02",
                                      facecolor=cor, edgecolor="none"))
    eixo.text(4.0 + 2.5, saida_y + 0.22,
              "fundo · leve · moderada · crítica",
              ha="center", fontsize=7.6, color="#1b2631")

    eixo.set_title(
        "U-Net multi-classe implementada (src/models/unet.py)\n"
        "encoder-decoder com skip connections — perda CE ponderada + Soft Dice",
        fontsize=11, pad=12,
    )
    figura.savefig(ASSETS / "fase2_arquitetura_unet.png", bbox_inches="tight",
                   facecolor="white")
    plt.close(figura)
    return ASSETS / "fase2_arquitetura_unet.png"


# --------------------------------------------------------------------------- #
# FASE 3 — busca vetorial kNN cosseno                                         #
# --------------------------------------------------------------------------- #
DIM_EMBEDDING = 64
CENTROS = {"VERDE": 0, "AMARELO": 1, "VERMELHO": 2}


def _casos_sinteticos(qtdade_por_classe: int = 8):
    rng = np.random.default_rng(7)
    casos = []
    for nivel, centro_idx in CENTROS.items():
        centro = np.zeros(DIM_EMBEDDING)
        centro[centro_idx * 8:(centro_idx + 1) * 8] = 1.0
        for i in range(qtdade_por_classe):
            vetor = centro + rng.normal(0, 0.18, DIM_EMBEDDING)
            vetor /= np.linalg.norm(vetor)
            casos.append({
                "case_id": f"C-{len(casos)+1:03d}",
                "embedding": vetor.astype(np.float32),
                "alert_level": nivel,
                "engineer_validated": True,
            })
    return casos


def _consulta_sintetica() -> np.ndarray:
    rng = np.random.default_rng(99)
    consulta = np.zeros(DIM_EMBEDDING)
    consulta[8:16] = 1.0  # região do centróide AMARELO
    consulta += rng.normal(0, 0.22, DIM_EMBEDDING)
    return (consulta / np.linalg.norm(consulta)).astype(np.float32)


def _via_chromadb():
    """Tenta executar contra um índice ChromaDB real (persistência temporária)."""
    try:
        from src.embeddings import CorrosionVectorStore

        loja = CorrosionVectorStore(tempfile.mkdtemp(prefix="assets_chroma_"),
                                    "assets_fase3")
        casos = _casos_sinteticos()
        for caso in casos:
            loja.add_case(caso["embedding"], {
                "case_id": caso["case_id"],
                "structure_id": "HISTORICO",
                "inspection_date": "2025-01-01",
                "severity_label": "corrosao",
                "alert_level": caso["alert_level"],
                "engineer_validated": True,
            }, case_id=caso["case_id"])
        resultados = loja.search_similar(_consulta_sintetica(), top_k=8)
        return [(r["case_id"], r["similarity"], r["alert_level"])
                for r in resultados], "ChromaDB — índice cosseno persistente real"
    except Exception as exc:  # sqlite antigo / dependência ausente etc.
        print(f"[aviso] ChromaDB indisponível ({type(exc).__name__}); "
              "usando fallback NumPy determinístico.")
        return None, None


def _fallback_numpy():
    """Mesmo mecanismo kNN cosseno computado diretamente em NumPy."""
    casos = _casos_sinteticos()
    consulta = _consulta_sintetica()
    sims = [(c["case_id"], float(np.dot(consulta, c["embedding"])),
             c["alert_level"]) for c in casos]
    sims.sort(key=lambda t: t[1], reverse=True)
    return sims[:8], ("Fallback determinístico em NumPy — ambiente local sem "
                      "sqlite >= 3.35 exigido pelo ChromaDB")


def gerar_fase3() -> Path:
    resultado = _via_chromadb()
    if resultado[0] is None:
        resultado = _fallback_numpy()
    vizinhos, fonte = resultado

    nomes = [v[0] for v in vizinhos][::-1]
    sims = [v[1] for v in vizinhos][::-1]
    cores = [CORES_ALERTA[v[2]] for v in vizinhos][::-1]

    # Consenso ponderado por similaridade (mesma fórmula do motor de regras)
    total_sim = sum(v[1] for v in vizinhos)
    frac_verm = sum(v[1] for v in vizinhos if v[2] == "VERMELHO") / total_sim

    figura, eixo = plt.subplots(figsize=(10.5, 5.6), dpi=130)
    barras = eixo.barh(nomes, sims, color=cores, edgecolor="#2c3e50", height=0.62)
    for barra, valor in zip(barras, sims):
        eixo.text(valor + 0.008, barra.get_y() + barra.get_height() / 2,
                  f"{valor:.3f}", va="center", fontsize=8.4, color="#2c3e50")
    eixo.axvline(0.60, color="#7d3c98", linestyle="--", linewidth=1.2)
    eixo.text(0.605, len(nomes) - 0.35, "consenso_knn = 0.60",
              color="#7d3c98", fontsize=8)
    eixo.set_xlim(0, 1.02)
    eixo.set_xlabel("similaridade de cosseno (1 - distância)", fontsize=9.5)
    eixo.set_title(
        "Fase 3 — busca kNN da nova inspeção contra casos validados\n"
        f"fração ponderada VERMELHA = {frac_verm:.2f} | fonte: {fonte}",
        fontsize=10.5,
    )
    legenda = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in CORES_ALERTA.values()]
    eixo.legend(legenda, CORES_ALERTA.keys(), loc="lower right", fontsize=8.5)
    figura.tight_layout()
    figura.savefig(ASSETS / "fase3_busca_vetorial.png", bbox_inches="tight",
                   facecolor="white")
    plt.close(figura)
    return ASSETS / "fase3_busca_vetorial.png"


# --------------------------------------------------------------------------- #
# FASE 4 — saída do motor de regras (terminal renderizado)                    #
# --------------------------------------------------------------------------- #
def gerar_fase4() -> Path:
    caminho_simulacao = RAIZ / "outputs" / "alert_simulation.json"
    if not caminho_simulacao.exists():
        raise FileNotFoundError("Execute antes: python examples/simulate_alerts.py")
    resultados = json.loads(caminho_simulacao.read_text(encoding="utf-8"))

    linhas = [("$ python examples/simulate_alerts.py", "#2ecc71", True)]
    for item in resultados:
        inspecao = item["inspecao"]
        decisao = item["decisao"]
        nivel = decisao["nivel_alerta"]
        cor = CORES_ALERTA[nivel]
        linhas.append((f"{inspecao['estrutura_id']} ({inspecao['membro']})",
                       "#eaecee", True))
        linhas.append((
            f"   -> ALERTA {nivel} | score_risco="
            f"{decisao['score_risco']:.3f} | prazo={decisao['prazo_limite'] or '—'}",
            cor, True,
        ))
        for racional in decisao["racional_tecnico"][:2]:
            linhas.append((f"   · {racional}", "#95a5a6", False))
        linhas.append(("", "#95a5a6", False))

    figura, eixo = plt.subplots(figsize=(11.5, 6.4), dpi=130)
    figura.patch.set_facecolor("#0b0e14")
    eixo.set_facecolor("#0b0e14")
    eixo.axis("off")
    passo = 0.052
    y = 0.96
    for texto, cor, negrito in linhas:
        eixo.text(0.015, y, texto, family="monospace", fontsize=8.6,
                  color=cor, fontweight="bold" if negrito else "normal",
                  transform=eixo.transAxes)
        y -= passo
    figura.tight_layout()
    figura.savefig(ASSETS / "fase4_alertas.png", bbox_inches="tight",
                   facecolor="#0b0e14")
    plt.close(figura)
    return ASSETS / "fase4_alertas.png"


def main() -> None:
    print("[1/4]", gerar_fase1())
    print("[2/4]", gerar_fase2())
    print("[3/4]", gerar_fase3())
    print("[4/4]", gerar_fase4())
    print("Assets do README regenerados em:", ASSETS)


if __name__ == "__main__":
    main()
