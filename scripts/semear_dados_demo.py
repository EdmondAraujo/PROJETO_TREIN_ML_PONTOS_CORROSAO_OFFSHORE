"""
Popula outputs/reports e outputs/work_orders com dados de DEMONSTRAÇÃO
esquema-idênticos aos produzidos pelo pipeline real (src/pipeline.py),
permitindo desenvolver/apresentar o dashboard sem GPU nem checkpoints.

Gera para cada cenário:
  * overlay.png / mascara.png reais (síntese visual da segmentação);
  * relatório JSON com decisões vindas do motor de regras verdadeiro;
  * ordens de serviço com estados distintos (PENDENTE / APROVADA).

Execução (raiz): python scripts/semear_dados_demo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2
import numpy as np

from examples.run_preprocessing_demo import gerar_imagem_sintetica_offshore
from src.alerts import AlertEngine, WorkOrderGenerator
from src.utils import ensure_dir, save_json, timestamp_utc

DIR_RELATORIOS = ensure_dir(RAIZ / "outputs" / "reports")
DIR_MIDIAS = ensure_dir(RAIZ / "outputs" / "reports" / "media")
CORES_BGR = {1: (18, 156, 243), 2: (34, 126, 230), 3: (43, 57, 192)}
CLASSES = ("corrosao_leve", "corrosao_moderada", "corrosao_critica")


def _mascara_sintetica(fracoes: dict, seed: int) -> np.ndarray:
    """Máscara 512x512 com blobs por severidade ~ frações informadas."""
    rng = np.random.default_rng(seed)
    masc = np.zeros((512, 512), dtype=np.uint8)
    for classe_id, classe in zip((1, 2, 3), CLASSES):
        alvo = fracoes.get(classe, 0.0)
        n_blobs = max(int(alvo * 260), 1 if alvo > 0 else 0)
        for _ in range(n_blobs):
            centro = (int(rng.integers(20, 492)), int(rng.integers(20, 492)))
            raio = int(rng.integers(8, 26))
            cv2.circle(masc, centro, raio, classe_id, -1)
    return masc


def _salvar_midias(estrutura: str, carimbo: str,
                   fracoes: dict, seed: int) -> dict:
    pasta = ensure_dir(DIR_MIDIAS / f"{estrutura}_{carimbo}")
    base = gerar_imagem_sintetica_offshore(seed=seed)
    masc = _mascara_sintetica(fracoes, seed)

    masc_colorida = np.zeros_like(base)
    for cid, cor in CORES_BGR.items():
        masc_colorida[masc == cid] = cor
    overlay = cv2.addWeighted(base, 0.55, masc_colorida, 0.45, 0.0)

    cv2.imwrite(str(pasta / "overlay.png"), overlay)
    cv2.imwrite(str(pasta / "mascara.png"), masc_colorida)
    return {"overlay": str(pasta / "overlay.png"),
            "mascara": str(pasta / "mascara.png")}


def main() -> None:
    from examples.simulate_alerts import construir_cenarios

    engine = AlertEngine()
    wogen = WorkOrderGenerator(RAIZ / "outputs" / "work_orders")

    # Estado desejado das OS para variar a UI: vermelho já aprovado
    aprovacao_demo = {
        "PLAT-C-LEG3": ("APROVADA", "Eng. Demo (mat. 1234)"),
    }

    for idx, cenario in enumerate(construir_cenarios()):
        decisao = engine.decide(cenario)
        carimbo = timestamp_utc().replace(":", "") + f"-{idx}"
        midias = _salvar_midias(
            cenario.structure_id, carimbo, cenario.area_fractions, seed=42 + idx
        )

        ordem = None
        despacho = None
        if decisao.emitir_ordem_servico:
            ordem = wogen.create_order(
                decisao, cenario.structure_id, cenario.member_type
            )
            despacho = wogen.dispatch(ordem)

            status_alvo = aprovacao_demo.get(cenario.structure_id)
            if status_alvo:
                os_data = ordem["ordem_servico"]
                os_data["status_aprovacao_humana"] = status_alvo[0]
                os_data["aprovacao"] = {
                    "responsavel": status_alvo[1],
                    "em_utc": timestamp_utc(),
                    "status": status_alvo[0],
                }
                # Persiste o novo estado no arquivo da OS
                caminho_os = (
                    RAIZ / "outputs" / "work_orders"
                    / f"{os_data['numero']}.json"
                )
                caminho_os.write_text(
                    json.dumps(ordem, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8",
                )

        relatorio = {
            "gerado_em_utc": timestamp_utc(),
            "estrutura_id": cenario.structure_id,
            "membro": cenario.member_type,
            "data_inspecao": str(cenario.inspection_date),
            "origem_imagem": "(demonstração — cena sintética offshore)",
            "preprocessamento": {
                "tamanho": [512, 512],
                "metodos": "gray-world WB, bilateral, CLAHE(LAB-L), ImageNet norm",
            },
            "segmentacao": {
                "fracoes_area": {
                    **cenario.area_fractions,
                    "fundo": round(1.0 - sum(cenario.area_fractions.values()), 5),
                },
                "modelo_treinado": False,
            },
            "probabilidade_severidade": {
                k: round(v, 5) for k, v in cenario.severity_probs.items()
            },
            "embedding_dim": 2048,
            "vizinhos_historicos": [
                {
                    "case_id": n.get("case_id"),
                    "structure_id": "HISTORICO",
                    "inspection_date": "2025-11-02",
                    "alert_level": n.get("alert_level"),
                    "similarity": n.get("similarity"),
                    "engineer_validated": True,
                }
                for n in cenario.neighbors
            ],
            "decisao": decisao.to_dict(),
            "ordem_servico": (ordem or {}).get("ordem_servico"),
            "despacho_os": despacho,
            "midia": midias,
        }
        save_json(
            relatorio,
            DIR_RELATORIOS / f"{cenario.structure_id}_{carimbo}.json",
        )
        print(f"[seed] {cenario.structure_id} -> "
              f"{decisao.alert_level.value} | OS="
              f"{'sim' if ordem else 'não'}")

    print("Dados de demonstração prontos em outputs/")


if __name__ == "__main__":
    main()
