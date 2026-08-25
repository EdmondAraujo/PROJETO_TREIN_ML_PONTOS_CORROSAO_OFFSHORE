"""
FASE 4 — Motor de regras para classificação de alerta e decisão de manutenção.

Design
------
* **Explicável e determinístico**: toda decisão carrega um racional textual
  auditável (requisito regulatório em gestão de integridade);
* **Escalonação monotônica**: o alerta final só pode subir em gravidade
  (VERDE→AMARELO→VERMELHO), nunca descer — princípio de precaução;
* **Fusão de evidências**: (i) probabilidades da CNN; (ii) frações de área por
  severidade da máscara; (iii) consenso kNN ponderado por similaridade sobre
  casos históricos validados por engenheiros; (iv) criticidade do membro.

Score de risco composto:
    risk = w_membro · (0,45·P(moderada) + 1,0·P(crítica)
                     + 0,30·Área(moderada) + 1,5·Área(crítica))

Regras de escalonamento:
    VERDE -> AMARELO se risk >= limiar_amarelo OU consenso amarelo >= consenso_knn
    *     -> VERMELHO se área crítica >= 3% OU consenso vermelho >= consenso_knn
                       OU risk >= limiar_vermelho
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class AlertLevel(str, Enum):
    VERDE = "VERDE"
    AMARELO = "AMARELO"
    VERMELHO = "VERMELHO"


# Rótulos das classes de severidade (compatíveis com src.models.dataset)
SEVERITY_LABELS = ("corrosao_leve", "corrosao_moderada", "corrosao_critica")
LABEL_TO_ALERT: Dict[str, AlertLevel] = {
    "corrosao_leve": AlertLevel.VERDE,
    "corrosao_moderada": AlertLevel.AMARELO,
    "corrosao_critica": AlertLevel.VERMELHO,
}

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "risco_amarelo": 0.35,
    "risco_vermelho": 0.65,
    "consenso_knn": 0.60,
    "area_critica_escalacao": 0.03,
}

DEFAULT_MEMBER_WEIGHTS: Dict[str, float] = {
    "splash_zone": 1.25,     # zona de respingo: corrosão mais agressiva
    "jacket_leg": 1.20,      # perna estrutural principal
    "deck_beam": 1.10,
    "generico": 1.00,
    "superestrutura": 0.95,
}

PRAZO_PREVENTIVA_DIAS = 60  # SLA normativo da manutenção preventiva (AMARELO)


@dataclass
class InspectionInput:
    """Evidências consolidadas de uma inspeção (entrada do motor de regras)."""

    structure_id: str
    member_type: str = "generico"
    inspection_date: Optional[dt.date] = None
    severity_probs: Dict[str, float] = field(default_factory=dict)
    area_fractions: Dict[str, float] = field(default_factory=dict)
    neighbors: List[Dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.inspection_date is None:
            self.inspection_date = dt.date.today()
        elif isinstance(self.inspection_date, str):
            self.inspection_date = dt.date.fromisoformat(self.inspection_date)


@dataclass
class AlertDecision:
    """Saída auditável do motor de regras."""

    alert_level: AlertLevel
    base_level: AlertLevel
    risk_score: float
    escalado: bool
    racional: List[str]
    acao_recomendada: str
    prazo_limite: Optional[dt.date]
    emitir_ordem_servico: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "nivel_alerta": self.alert_level.value,
            "nivel_base_cnn": self.base_level.value,
            "score_risco": round(self.risk_score, 4),
            "escalado_por_regras": self.escalado,
            "racional_tecnico": self.racional,
            "acao_recomendada": self.acao_recomendada,
            "prazo_limite": self.prazo_limite.isoformat() if self.prazo_limite else None,
            "emitir_ordem_servico": self.emitir_ordem_servico,
        }


class AlertEngine:
    """
    Motor determinístico de classificação de alerta.

    Parâmetros podem ser sobrescritos via configs/config.yaml (seção 'alertas').
    """

    def __init__(
        self,
        thresholds: Optional[Dict[str, float]] = None,
        member_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        self.member_weights = {**DEFAULT_MEMBER_WEIGHTS, **(member_weights or {})}

    # ------------------------------------------------------------------ #
    def _consenso_vizinhos(
        self, neighbors: List[Dict[str, object]]
    ) -> tuple[float, float]:
        """
        Consenso kNN ponderado por similaridade, restrito a casos validados.
        Retorna (fração_vermelho, fração_amarelo). Sem vizinhos -> (0, 0).
        """
        validos = [n for n in neighbors if n.get("engineer_validated")]
        total_sim = sum(float(n.get("similarity", 0.0)) for n in validos)
        if not validos or total_sim <= 0:
            return 0.0, 0.0

        sim_verm = sum(
            float(n.get("similarity", 0.0))
            for n in validos
            if n.get("alert_level") == AlertLevel.VERMELHO.value
        )
        sim_ama = sum(
            float(n.get("similarity", 0.0))
            for n in validos
            if n.get("alert_level") == AlertLevel.AMARELO.value
        )
        return sim_verm / total_sim, sim_ama / total_sim

    # ------------------------------------------------------------------ #
    def decide(self, inp: InspectionInput) -> AlertDecision:
        """Aplica a cadeia completa de regras e retorna a decisão auditável."""
        t = self.thresholds
        p = {rot: float(inp.severity_probs.get(rot, 0.0)) for rot in SEVERITY_LABELS}
        areas = {
            rot: float(inp.area_fractions.get(rot, 0.0)) for rot in SEVERITY_LABELS
        }
        w = self.member_weights.get(inp.member_type, 1.0)

        # (i)+(ii) score composto CNN + áreas --------------------------------
        risco = min(
            1.0,
            w * (
                0.45 * p["corrosao_moderada"]
                + 1.00 * p["corrosao_critica"]
                + 0.30 * areas["corrosao_moderada"]
                + 1.50 * areas["corrosao_critica"]
            ),
        )

        # (iii) consenso histórico -------------------------------------------
        frac_verm, frac_ama = self._consenso_vizinhos(inp.neighbors)

        base = LABEL_TO_ALERT[max(p, key=p.get)]
        racional: List[str] = [
            f"Score de risco composto = {risco:.3f} "
            f"(peso do membro '{inp.member_type}' = {w}).",
            f"Nível base pela classificação CNN: {base.value} "
            f"(P leve={p['corrosao_leve']:.2f}, moderada={p['corrosao_moderada']:.2f}, "
            f"crítica={p['corrosao_critica']:.2f}).",
            f"Área afetada: moderada={areas['corrosao_moderada']:.2%}, "
            f"crítica={areas['corrosao_critica']:.2%}.",
            f"Consenso kNN (casos validados): vermelho={frac_verm:.2f}, "
            f"amarelo={frac_ama:.2f} sobre {len(inp.neighbors)} vizinhos.",
        ]

        nivel = base
        escalado = False

        # Regra 1: VERDE -> AMARELO ------------------------------------------ #
        if nivel == AlertLevel.VERDE and (
            risco >= t["risco_amarelo"] or frac_ama >= t["consenso_knn"]
        ):
            nivel = AlertLevel.AMARELO
            escalado = True
            gatilho = (
                "score de risco" if risco >= t["risco_amarelo"] else "consenso kNN"
            )
            racional.append(f"ESCALONADO VERDE->AMARELO por {gatilho}.")

        # Regra 2: qualquer nível abaixo -> VERMELHO ------------------------- #
        if nivel != AlertLevel.VERMELHO and (
            areas["corrosao_critica"] >= t["area_critica_escalacao"]
            or frac_verm >= t["consenso_knn"]
            or risco >= t["risco_vermelho"]
        ):
            nivel = AlertLevel.VERMELHO
            escalado = True
            gatilhos = []
            if areas["corrosao_critica"] >= t["area_critica_escalacao"]:
                gatilhos.append("área crítica acima do limite normativo")
            if frac_verm >= t["consenso_knn"]:
                gatilhos.append("consenso histórico vermelho")
            if risco >= t["risco_vermelho"]:
                gatilhos.append("score de risco elevado")
            racional.append(
                "ESCALONADO para VERMELHO por: " + "; ".join(gatilhos) + "."
            )

        # Mapeamento para ação/SLA/OS (especificação funcional) -------------- #
        if nivel == AlertLevel.VERDE:
            acao = "Monitoramento contínuo na próxima rotina de inspeção."
            prazo: Optional[dt.date] = None
            emitir_os = False
        elif nivel == AlertLevel.AMARELO:
            acao = (
                "Agendar manutenção preventiva nos próximos "
                f"{PRAZO_PREVENTIVA_DIAS} dias: tratamento de superfície e pintura."
            )
            prazo = inp.inspection_date + dt.timedelta(days=PRAZO_PREVENTIVA_DIAS)
            emitir_os = True
        else:  # VERMELHO
            acao = (
                "Emitir ordem de serviço IMEDIATA e programar reparo corretivo "
                "emergencial (soldagem/substituição de chapa). Restringir carga "
                "no membro até liberação estrutural."
            )
            prazo = inp.inspection_date
            emitir_os = True

        return AlertDecision(
            alert_level=nivel,
            base_level=base,
            risk_score=risco,
            escalado=escalado,
            racional=racional,
            acao_recomendada=acao,
            prazo_limite=prazo,
            emitir_ordem_servico=emitir_os,
        )
