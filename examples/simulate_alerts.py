"""
Demonstração da FASE 4 — simulação do motor de alertas e emissão de OS.

Cria três cenários típicos de inspeção (leve, moderada e crítica), executa o
motor de regras determinístico com consenso histórico simulado e despacha
ordens de serviço (mock ERP/e-mail), persistindo JSONs auditáveis em outputs/.

Execução (raiz do repositório): python examples/simulate_alerts.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alerts import AlertEngine, InspectionInput, WorkOrderGenerator
from src.utils import ensure_dir, save_json


def construir_cenarios() -> list:
    """Três inspeções representativas com evidências plausíveis."""

    # Vizinhos simulados vindos do vector DB (casos validados por engenheiros)
    vizinhos_verde = [
        {"case_id": "C-001", "similarity": 0.92, "alert_level": "VERDE", "engineer_validated": True},
        {"case_id": "C-002", "similarity": 0.88, "alert_level": "VERDE", "engineer_validated": True},
        {"case_id": "C-003", "similarity": 0.85, "alert_level": "VERDE", "engineer_validated": True},
    ]
    vizinhos_ambiguos = [
        {"case_id": "C-010", "similarity": 0.91, "alert_level": "AMARELO", "engineer_validated": True},
        {"case_id": "C-011", "similarity": 0.88, "alert_level": "AMARELO", "engineer_validated": True},
        {"case_id": "C-012", "similarity": 0.84, "alert_level": "AMARELO", "engineer_validated": True},
        {"case_id": "C-013", "similarity": 0.80, "alert_level": "VERMELHO", "engineer_validated": True},
        {"case_id": "C-014", "similarity": 0.76, "alert_level": "VERMELHO", "engineer_validated": True},
    ]
    vizinhos_criticos = [
        {"case_id": "C-020", "similarity": 0.94, "alert_level": "VERMELHO", "engineer_validated": True},
        {"case_id": "C-021", "similarity": 0.90, "alert_level": "VERMELHO", "engineer_validated": True},
        {"case_id": "C-022", "similarity": 0.87, "alert_level": "AMARELO", "engineer_validated": True},
    ]

    return [
        InspectionInput(
            structure_id="PLAT-A-JACKET",
            member_type="splash_zone",
            inspection_date="2026-08-25",
            severity_probs={"corrosao_leve": 0.86, "corrosao_moderada": 0.11, "corrosao_critica": 0.03},
            area_fractions={"corrosao_leve": 0.040, "corrosao_moderada": 0.008, "corrosao_critica": 0.001},
            neighbors=vizinhos_verde,
        ),
        InspectionInput(
            structure_id="PLAT-B-DECK",
            member_type="deck_beam",
            inspection_date="2026-08-25",
            severity_probs={"corrosao_leve": 0.27, "corrosao_moderada": 0.62, "corrosao_critica": 0.11},
            area_fractions={"corrosao_leve": 0.06, "corrosao_moderada": 0.090, "corrosao_critica": 0.004},
            neighbors=vizinhos_ambiguos,
        ),
        InspectionInput(
            structure_id="PLAT-C-LEG3",
            member_type="jacket_leg",
            inspection_date="2026-08-25",
            severity_probs={"corrosao_leve": 0.08, "corrosao_moderada": 0.21, "corrosao_critica": 0.71},
            area_fractions={"corrosao_leve": 0.02, "corrosao_moderada": 0.055, "corrosao_critica": 0.060},
            neighbors=vizinhos_criticos,
        ),
    ]


def main() -> None:
    engine = AlertEngine()
    wogen = WorkOrderGenerator(output_dir="./outputs/work_orders")
    ensure_dir("./outputs")

    resultados = []
    for cenario in construir_cenarios():
        decisao = engine.decide(cenario)
        ordem = wogen.create_order(decisao, cenario.structure_id, cenario.member_type)
        despacho = wogen.dispatch(
            ordem,
            send_email_mock=True,
            email_destino="integridade@operadora-offshore.example.com",
        )
        resultados.append(
            {
                "inspecao": {
                    "estrutura_id": cenario.structure_id,
                    "membro": cenario.member_type,
                    "data": str(cenario.inspection_date),
                },
                "decisao": decisao.to_dict(),
                "ordem_servico": ordem["ordem_servico"],
                "despacho": despacho,
            }
        )
        print("-" * 78)
        print(f"{cenario.structure_id} ({cenario.member_type}) -> ALERTA "
              f"{decisao.alert_level.value} | risco={decisao.risk_score:.3f}")
        for linha in decisao.racional:
            print(f"   · {linha}")

    arquivo = save_json(resultados, "./outputs/alert_simulation.json")
    print("-" * 78)
    print(json.dumps({"resumo": [r["decisao"]["nivel_alerta"] for r in resultados]},
                     ensure_ascii=False))
    print(f"Simulação completa salva em: {arquivo}")


if __name__ == "__main__":
    main()
