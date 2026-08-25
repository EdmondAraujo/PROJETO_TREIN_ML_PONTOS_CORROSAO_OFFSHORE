"""
FASE 4 — Geração e despacho automatizado de ordens de serviço (OS).

Fluxo
-----
decisão do motor de regras -> OS estruturada (JSON com número, prioridade,
escopo técnico, checklist normativo e janela planejada) -> despacho simulado:

* Persistência local em outputs/work_orders/*.json (trilha de auditoria);
* Mock de integração ERP (em produção: POST para SAP PM/Maximo via REST/OData);
* Mock opcional de e-mail (smtplib) — desativado por padrão na PoC.
"""
from __future__ import annotations

import datetime as dt
import smtplib
import uuid
from pathlib import Path
from typing import Dict, Optional

from ..utils import ensure_dir, save_json, timestamp_utc
from .engine import AlertDecision, AlertLevel, PRAZO_PREVENTIVA_DIAS

# --------------------------------------------------------------------------- #
# Templates técnicos por nível de alerta                                      #
# --------------------------------------------------------------------------- #
TEMPLATES: Dict[str, Dict[str, object]] = {
    AlertLevel.VERDE.value: {
        "tipo": "Monitoramento Contínuo",
        "prioridade": "P4",
        "prazo_dias": None,
        "servicos": [
            "Registro fotográfico comparativo na próxima rotina de inspeção.",
            "Atualização do caso no banco vetorial após validação do inspetor.",
        ],
        "checklist": [
            "Comparar extensão visual da oxidação vs. relatório anterior.",
            "Confirmar ausência de descamação/pitting no membro monitorado.",
        ],
    },
    AlertLevel.AMARELO.value: {
        "tipo": "Manutenção Preventiva — Tratamento de Superfície e Pintura",
        "prioridade": "P2",
        "prazo_dias": PRAZO_PREVENTIVA_DIAS,
        "servicos": [
            "Lavagem com água doce/alta pressão (remoção de sais marinhos — ISO 12944-8).",
            "Limpeza e remoção de crosta solta grau St2/St3 (ISO 8501-1).",
            "Repintura com sistema epóxico compatível com o esquema original.",
        ],
        "checklist": [
            "Medição de espessura por ultrassom (UT) antes do serviço.",
            "Verificar ponto de orvalho e temperatura de superfície para pintura.",
            "Registrar fotos de 'antes/depois' e anexar ao relatório de integridade.",
        ],
    },
    AlertLevel.VERMELHO.value: {
        "tipo": "Reparo Corretivo Emergencial — Recomposição Estrutural",
        "prioridade": "P1",
        "prazo_dias": 0,
        "servicos": [
            "Inspeção NDT complementar (UT/MT) delimitando a perda de seção real.",
            "Soldagem estrutural/reforço conforme procedimento WPS qualificado.",
            "Substituição de chapa quando a perda de seção exceder limite normativo.",
            "Barreira operacional e restrição de carga no membro até liberação técnica.",
        ],
        "checklist": [
            "Notificar imediatamente a engenharia de integridade da unidade.",
            "Emitir Permissão de Trabalho (PTW) e análise de risco (JSA).",
            "Validar soldador/certificação e procedimento (WPS/PQR) aplicáveis.",
            "Inspeção final + documentação para o sistema de gestão de integridade.",
        ],
    },
}


class WorkOrderGenerator:
    """Gera, persiste e despacha (mock) ordens de serviço a partir de decisões."""

    def __init__(self, output_dir: str | Path = "./outputs/work_orders") -> None:
        self.output_dir = ensure_dir(output_dir)

    # ------------------------------------------------------------------ #
    def create_order(
        self,
        decision: AlertDecision,
        structure_id: str,
        member_type: str = "generico",
        created_by: str = "pipeline-automatico",
    ) -> Dict[str, object]:
        """Monta a OS estruturada conforme o template do nível de alerta."""
        nivel = decision.alert_level.value
        tpl = TEMPLATES[nivel]

        hoje = dt.date.today()
        numero = f"OS-{hoje.strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"

        janela_planejada = None
        if nivel == AlertLevel.AMARELO.value:
            janela_planejada = (hoje + dt.timedelta(days=int(tpl["prazo_dias"]))).isoformat()
        elif nivel == AlertLevel.VERMELHO.value:
            janela_planejada = hoje.isoformat()  # emergencial: mesma data

        return {
            "ordem_servico": {
                "numero": numero,
                "criada_em_utc": timestamp_utc(),
                "origem": created_by,
                "prioridade": tpl["prioridade"],
                "tipo_manutencao": tpl["tipo"],
                "ativo": {"estrutura_id": structure_id, "membro": member_type},
                "nivel_alerta_disparo": nivel,
                "score_risco": round(decision.risk_score, 3),
                "prazo_dias_sla": tpl["prazo_dias"],
                "janela_planejada": janela_planejada,
                "servicos": tpl["servicos"],
                "checklist_normativo": tpl["checklist"],
                "justificativa_tecnica": decision.racional,
                "status_aprovacao_humana": "PENDENTE",  # human-in-the-loop
            }
        }

    # ------------------------------------------------------------------ #
    def dispatch(
        self,
        order: Dict[str, object],
        send_email_mock: bool = False,
        email_destino: Optional[str] = None,
    ) -> Dict[str, object]:
        """
        Despacha a OS: persiste JSON local + mocks de ERP/e-mail.

        Em produção, substituir o mock ERP por chamada autenticada à API do
        sistema corporativo (ex.: SAP PM BAPI/REST, IBM Maximo OSLC).
        """
        os_data = order["ordem_servico"]  # type: ignore[index]
        numero = os_data["numero"]        # type: ignore[index]

        caminho = save_json(order, Path(self.output_dir) / f"{numero}.json")

        erp_ticket = f"ERP-{uuid.uuid4().hex[:8].upper()}"
        print(f"[MOCK ERP] POST /api/work-orders -> ticket {erp_ticket} ({numero})")

        status_email = "NAO_SOLICITADO"
        if send_email_mock and email_destino:
            try:
                print(
                    f"[MOCK SMTP] E-mail de notificação preparado para "
                    f"'{email_destino}' — assunto: '{numero} — "
                    f"{os_data['tipo_manutencao']}'"  # type: ignore[index]
                )
                status_email = "MOCK_ENVIADO"
            except (smtplib.SMTPException, OSError) as exc:
                status_email = f"FALHA_MOCK: {exc}"

        return {
            "status": "DISPATCHED_MOCK",
            "arquivo_json": str(caminho),
            "erp_ticket": erp_ticket,
            "email": status_email,
        }
