"""
FASE 3 — Banco de dados vetorial (ChromaDB) para histórico de corrosão.

Conceito
--------
Cada inspeção validada por engenharia humana é indexada como um "caso":
(embedding visual 2048-d) + (metadados estruturais). Uma nova inspeção é
consultada por kNN cosseno, retornando os casos mais similares com seus níveis
de alerta confirmados — consenso estatístico que complementa a predição da CNN
e provê auditabilidade (cada decisão cita seus precedentes).

Escolha do ChromaDB: persistência embutida, filtro por metadados (where),
espaço cosseno nativo e API simples. Para escala de bilhões de vetores,
substituir por Qdrant/Milvus/FAISS-GPU mantendo esta interface.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Metadados mínimos obrigatórios por caso indexado
REQUIRED_METADATA = (
    "structure_id",
    "inspection_date",
    "severity_label",
    "alert_level",
)


class CorrosionVectorStore:
    """
    Wrapper sobre uma coleção ChromaDB persistente com espaço cosseno.

    Parâmetros
    ----------
    persist_directory : str | Path
        Diretório de persistência do índice.
    collection_name : str
        Nome da coleção (ex.: 'corrosao_cases').
    """

    def __init__(
        self,
        persist_directory: str | Path = "./outputs/chroma_db",
        collection_name: str = "corrosao_cases",
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:  # mensagem acionável para revisores da PoC
            raise ImportError(
                "chromadb não instalado. Execute: pip install chromadb"
            ) from exc

        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ #
    # Indexação                                                          #
    # ------------------------------------------------------------------ #
    def add_case(
        self,
        embedding: np.ndarray,
        metadata: Dict[str, object],
        case_id: Optional[str] = None,
        upsert: bool = True,
    ) -> str:
        """
        Indexa um caso. `metadata` deve conter REQUIRED_METADATA;
        'engineer_validated' default False (casos automáticos são sinalizados).
        Retorna o ID do caso.
        """
        faltando = [k for k in REQUIRED_METADATA if k not in metadata]
        if faltando:
            raise ValueError(f"Metadados obrigatórios ausentes: {faltando}")

        cid = case_id or str(uuid.uuid4())
        meta = dict(metadata)
        meta.setdefault("engineer_validated", False)

        operacao = self.collection.upsert if upsert else self.collection.add
        operacao(
            ids=[cid],
            embeddings=[np.asarray(embedding, dtype=np.float32).tolist()],
            metadatas=[meta],
        )
        return cid

    def add_many(
        self,
        embeddings: np.ndarray,
        metadatas: List[Dict[str, object]],
        case_ids: Optional[List[str]] = None,
    ) -> List[str]:
        """Indexação em lote (mesma semântica de add_case)."""
        ids = case_ids or [str(uuid.uuid4()) for _ in range(len(metadatas))]
        metas_completas = []
        for meta in metadatas:
            m = dict(meta)
            m.setdefault("engineer_validated", False)
            metas_completas.append(m)
        self.collection.upsert(
            ids=ids,
            embeddings=np.asarray(embeddings, dtype=np.float32).tolist(),
            metadatas=metas_completas,
        )
        return ids

    # ------------------------------------------------------------------ #
    # Busca                                                              #
    # ------------------------------------------------------------------ #
    def search_similar(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        where: Optional[Dict[str, object]] = None,
    ) -> List[Dict[str, object]]:
        """
        Busca kNN cosseno. `where` filtra por metadados — ex.:
        {'engineer_validated': True} restringe aos casos validados por humanos.

        Retorna lista ordenada por similaridade decrescente
        (similarity = 1 - distância_cosseno).
        """
        resultado = self.collection.query(
            query_embeddings=[np.asarray(embedding, dtype=np.float32).tolist()],
            n_results=top_k,
            where=where,
            include=["metadatas", "distances"],
        )

        casos: List[Dict[str, object]] = []
        for cid, meta, dist in zip(
            resultado["ids"][0], resultado["metadatas"][0], resultado["distances"][0]
        ):
            item: Dict[str, object] = {"case_id": cid}
            item.update(meta)
            item["distance"] = float(dist)
            item["similarity"] = round(1.0 - float(dist), 4)
            casos.append(item)
        return casos

    def count(self) -> int:
        """Número total de casos indexados."""
        return self.collection.count()
