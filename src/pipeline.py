"""
Integração ponta a ponta: imagem -> pré-processamento -> segmentação ->
embeddings -> busca vetorial -> decisão de alerta -> ordem de serviço.

Uso (a partir da raiz do repositório):
    python -m src.pipeline --imagem amostras/inspecao.jpg \
                           --estrutura PLAT-A --membro splash_zone
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np
import torch

from .alerts import AlertEngine, InspectionInput, WorkOrderGenerator
from .embeddings import CorrosionEmbedder, CorrosionVectorStore
from .models.dataset import NUM_CLASSES
from .models.unet import UNet
from .preprocessing import MarineImagePreprocessor
from .utils import ensure_dir, get_device, load_config, save_json, timestamp_utc

# Configuração padrão caso configs/config.yaml não esteja disponível
DEFAULT_CONFIG: Dict[str, object] = {
    "dados": {"image_size": 512, "num_classes": 4},
    "modelo": {"checkpoint": ""},
    "vector_db": {
        "diretorio": "./outputs/chroma_db",
        "colecao": "corrosao_cases",
        "top_k": 5,
    },
    "alertas": {"thresholds": {}, "pesos_membro": {}},
    "saidas": {
        "relatorios": "./outputs/reports",
        "ordens_servico": "./outputs/work_orders",
    },
}


class CorrosionInspectionPipeline:
    """
    Orquestrador end-to-end do sistema.

    Componentes:
      preprocessor (Fase 1) | model U-Net (Fase 2) |
      embedder + vector store (Fase 3) | alert engine + OS generator (Fase 4)
    """

    def __init__(self, config_path: Optional[Union[str, Path]] = None) -> None:
        cfg: Dict = dict(DEFAULT_CONFIG)
        if config_path and Path(config_path).exists():
            cfg.update(load_config(config_path))
        self.cfg = cfg

        tamanho_imagem = int(cfg["dados"]["image_size"])  # type: ignore[index]
        self.preprocessor = MarineImagePreprocessor(target_size=(tamanho_imagem, tamanho_imagem))
        self.device = get_device("auto")

        # Fase 2 — modelo de segmentação ---------------------------------- #
        self.model = UNet(num_classes=NUM_CLASSES).to(self.device)
        checkpoint = cfg["modelo"].get("checkpoint") if isinstance(cfg["modelo"], dict) else ""
        self.modelo_treinado = bool(checkpoint)
        if self.modelo_treinado:
            sd = torch.load(checkpoint, map_location=self.device)  # type: ignore[arg-type]
            self.model.load_state_dict(sd["model"] if "model" in sd else sd)
            print(f"[Pipeline] Checkpoint da U-Net carregado: {checkpoint}")
        else:
            print(
                "[AVISO] Sem checkpoint da U-Net: máscaras serão aleatórias "
                "(modo demonstração). Treine via src.models.train."
            )
        self.model.eval()

        # Fase 3 — embeddings e vector DB --------------------------------- #
        ckpt_embedder = (
            cfg["embeddings"].get("checkpoint") if isinstance(cfg.get("embeddings"), dict) else ""
        )
        self.embedder = CorrosionEmbedder(checkpoint_path=ckpt_embedder or None)

        vdb = cfg["vector_db"] if isinstance(cfg.get("vector_db"), dict) else {}
        try:
            self.store = CorrosionVectorStore(
                persist_directory=vdb.get("diretorio", "./outputs/chroma_db"),
                collection_name=vdb.get("colecao", "corrosao_cases"),
            )
        except ImportError as exc:
            print(f"[AVISO] Vector DB indisponível ({exc}); busca desativada.")
            self.store = None

        # Fase 4 — regras e ordens de serviço ------------------------------ #
        alertas = cfg["alertas"] if isinstance(cfg.get("alertas"), dict) else {}
        self.engine = AlertEngine(
            thresholds=alertas.get("thresholds") or {},
            member_weights=alertas.get("pesos_membro") or {},
        )
        saidas = cfg["saidas"] if isinstance(cfg.get("saidas"), dict) else {}
        self.wogen = WorkOrderGenerator(saidas.get("ordens_servico", "./outputs/work_orders"))
        self.relatorios_dir = ensure_dir(saidas.get("relatorios", "./outputs/reports"))
        self.top_k_padrao = int(vdb.get("top_k", 5)) if isinstance(vdb, dict) else 5

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def inspect(
        self,
        source: Union[str, Path, np.ndarray],
        structure_id: str,
        member_type: str = "generico",
        inspection_date: Optional[str] = None,
        top_k: Optional[int] = None,
        issue_order: bool = True,
        save_report: bool = True,
    ) -> Dict[str, object]:
        """
        Executa a inspeção completa sobre uma imagem.

        Retorna relatório JSON-serializável com segmentação, vizinhos
        históricos, decisão de alerta e (opcional) ordem de serviço despachada.
        """
        img = (
            cv2.imread(str(source), cv2.IMREAD_COLOR)
            if isinstance(source, (str, Path))
            else source
        )
        if img is None:
            raise FileNotFoundError(f"Imagem não carregada: '{source}'")

        # Fase 1 ----------------------------------------------------------- #
        processada = self.preprocessor.process(img)
        x = torch.from_numpy(processada["tensor"]).unsqueeze(0).to(self.device)

        # Fase 2 — segmentação e estatísticas de área ----------------------- #
        logits = self.model(x)
        predicao = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        contagens = np.bincount(predicao.ravel(), minlength=NUM_CLASSES)
        fracoes = contagens / predicao.size
        areas = {
            "fundo": float(fracoes[0]),
            "corrosao_leve": float(fracoes[1]),
            "corrosao_moderada": float(fracoes[2]),
            "corrosao_critica": float(fracoes[3]),
        }

        # Probabilidades de severidade ------------------------------------- #
        probs_severidade: Dict[str, float]
        if self.embedder.trained_head:
            probs = self.embedder.predict_severity(x.cpu())[0]
            probs_severidade = {
                "corrosao_leve": float(probs[0]),
                "corrosao_moderada": float(probs[1]),
                "corrosao_critica": float(probs[2]),
            }
        else:
            # Aproximação PoC: normaliza frações de área foreground como probs.
            fg = areas["corrosao_leve"] + areas["corrosao_moderada"] + areas["corrosao_critica"]
            probs_severidade = (
                {k: areas[k] / fg for k in ("corrosao_leve", "corrosao_moderada", "corrosao_critica")}
                if fg > 1e-6
                else {"corrosao_leve": 1.0, "corrosao_moderada": 0.0, "corrosao_critica": 0.0}
            )

        # Fase 3 — embedding e busca por casos históricos ------------------- #
        embedding = self.embedder.embed_batch(x.cpu())[0]
        vizinhos: list = []
        if self.store is not None:
            vizinhos = self.store.search_similar(
                embedding,
                top_k=top_k or self.top_k_padrao,
                where={"engineer_validated": True},
            )

        # Fase 4 — decisão e ordem de serviço -------------------------------- #
        decisao = self.engine.decide(
            InspectionInput(
                structure_id=structure_id,
                member_type=member_type,
                inspection_date=inspection_date,
                severity_probs=probs_severidade,
                area_fractions={
                    k: areas[k]
                    for k in ("corrosao_leve", "corrosao_moderada", "corrosao_critica")
                },
                neighbors=vizinhos,
            )
        )

        ordem = None
        despacho = None
        if decisao.emitir_ordem_servico and issue_order:
            ordem = self.wogen.create_order(decisao, structure_id, member_type)
            despacho = self.wogen.dispatch(ordem)

        # Persistência das mídias para o dashboard --------------------------- #
        carimbo = timestamp_utc().replace(":", "")
        midias = self._salvar_midias(
            processada["visual"], predicao, structure_id, carimbo
        )

        # Relatório consolidado --------------------------------------------- #
        relatorio: Dict[str, object] = {
            "gerado_em_utc": timestamp_utc(),
            "estrutura_id": structure_id,
            "membro": member_type,
            "data_inspecao": inspection_date,
            "origem_imagem": str(source),
            "preprocessamento": {
                "tamanho": list(self.preprocessor.target_size),
                "metodos": "gray-world WB, bilateral, CLAHE(LAB-L), ImageNet norm",
            },
            "segmentacao": {
                "fracoes_area": {k: round(v, 5) for k, v in areas.items()},
                "modelo_treinado": self.modelo_treinado,
            },
            "probabilidade_severidade": {k: round(v, 5) for k, v in probs_severidade.items()},
            "embedding_dim": int(embedding.shape[0]),
            "vizinhos_historicos": [
                {
                    k: n.get(k)
                    for k in ("case_id", "structure_id", "inspection_date",
                              "alert_level", "similarity", "engineer_validated")
                }
                for n in vizinhos
            ],
            "decisao": decisao.to_dict(),
            "ordem_servico": (ordem or {}).get("ordem_servico"),
            "despacho_os": despacho,
            "midia": midias,
        }

        if save_report:
            nome = f"{structure_id}_{carimbo}.json"
            save_json(relatorio, Path(self.relatorios_dir) / nome)

        return relatorio

    def _salvar_midias(
        self,
        visual_bgr: np.ndarray,
        mascara_ids: np.ndarray,
        structure_id: str,
        carimbo: str,
    ) -> Dict[str, str]:
        """
        Persiste a máscara colorida e o overlay (imagem realçada x segmentação)
        consumidos pelo dashboard Streamlit. Retorna dict com os caminhos.
        """
        pasta = ensure_dir(
            Path(self.relatorios_dir) / "media" / f"{structure_id}_{carimbo}"
        )
        altura, largura = visual_bgr.shape[:2]
        masc = cv2.resize(
            mascara_ids.astype(np.uint8), (largura, altura),
            interpolation=cv2.INTER_NEAREST,
        )

        # Codificação de cor por severidade (BGR): amarelo/laranja/vermelho
        cores_bgr = {1: (18, 156, 243), 2: (34, 126, 230), 3: (43, 57, 192)}
        masc_colorida = np.zeros((altura, largura, 3), dtype=np.uint8)
        for cid, cor in cores_bgr.items():
            masc_colorida[masc == cid] = cor

        overlay = cv2.addWeighted(visual_bgr, 0.55, masc_colorida, 0.45, 0.0)

        caminho_overlay = pasta / "overlay.png"
        caminho_mascara = pasta / "mascara.png"
        cv2.imwrite(str(caminho_overlay), overlay)
        cv2.imwrite(str(caminho_mascara), masc_colorida)
        return {"overlay": str(caminho_overlay), "mascara": str(caminho_mascara)}


def main() -> None:
    p = argparse.ArgumentParser(description="Inspeção ponta a ponta de corrosão")
    p.add_argument("--imagem", required=True, help="caminho da imagem BGR")
    p.add_argument("--estrutura", required=True, help="ID da estrutura (ex.: PLAT-A)")
    p.add_argument("--membro", default="generico", help="tipo do membro estrutural")
    p.add_argument("--data", default=None, help="data ISO da inspeção (YYYY-MM-DD)")
    p.add_argument("--config", default="configs/config.yaml")
    args = p.parse_args()

    pipeline = CorrosionInspectionPipeline(config_path=args.config)
    relatorio = pipeline.inspect(
        args.imagem,
        structure_id=args.estrutura,
        member_type=args.membro,
        inspection_date=args.data,
    )

    import json

    print(json.dumps(relatorio, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
