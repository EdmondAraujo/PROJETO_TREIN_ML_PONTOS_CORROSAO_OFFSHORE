"""
Utilidades transversais do projeto: sementes de reprodutibilidade,
seleção de dispositivo, I/O JSON e carregamento de configuração YAML.

Nota de design: NumPy/PyTorch são importados **preguiçosamente** (dentro das
funções que os usam). Assim, rotinas que não dependem de deep learning
(ex.: motor de alertas da Fase 4, geração de ordens de serviço) permanecem
executáveis em ambientes leves sem torch instalado.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Union

# Estatísticas do ImageNet — padrão de normalização para transfer learning
# (tuplas puras: nenhum import científico necessário neste módulo)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42) -> None:
    """Fixa sementes aleatórias (Python/NumPy/PyTorch) para reprodutibilidade."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(preference: str = "auto"):
    """Retorna o dispositivo de computação ('auto', 'cuda' ou 'cpu')."""
    try:
        import torch
    except ImportError as exc:  # mensagem acionável em ambientes sem DL
        raise ImportError(
            "PyTorch não está instalado. Execute: pip install torch torchvision"
        ) from exc

    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def ensure_dir(path: Union[str, Path]) -> Path:
    """Garante que um diretório exista (cria recursivamente se necessário)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def timestamp_utc() -> str:
    """Timestamp UTC ISO-8601 compacto, usado em relatórios e ordens de serviço."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_json(data: Any, path: Union[str, Path]) -> Path:
    """Serializa `data` em JSON UTF-8, criando diretórios pais conforme necessário."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return p


def load_json(path: Union[str, Path]) -> Any:
    """Lê um arquivo JSON UTF-8."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Carrega configuração YAML do projeto (configs/config.yaml)."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
