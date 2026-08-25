"""
Offshore Corrosion AI — pacote principal do sistema de detecção de corrosão.

Fases:
  1. Pré-processamento OpenCV        -> src.preprocessing
  2. Segmentação/classificação DL    -> src.models
  3. Embeddings + vector DB          -> src.embeddings
  4. Motor de alertas e ordens de serviço -> src.alerts
"""

__version__ = "0.1.0"
