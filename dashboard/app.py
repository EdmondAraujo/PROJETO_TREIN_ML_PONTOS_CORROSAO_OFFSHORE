"""
Dashboard Streamlit — camada de visualização do Offshore Corrosion AI.

O sistema é headless por design (motor de regras + JSON + ERP); este dashboard
é a interface humana de supervisão, consumindo os artefatos persistidos:

  * outputs/reports/*.json      -> relatórios de inspeção (com mídias de overlay);
  * outputs/work_orders/*.json  -> fila de ordens de serviço com aprovação
                                   human-in-the-loop (trilha de auditoria);
  * ChromaDB                    -> estatísticas dos casos históricos validados.

Abas:
  1. Painel de Alertas   — KPIs por nível, filtros e tabela consolidada;
  2. Detalhe da Inspeção — overlay da segmentação, evidências e racional;
  3. Ordens de Serviço   — aprovação/rejeição formal com responsável;
  4. Nova Inspeção       — upload executando o pipeline ponta a ponta;
  5. Base Vetorial       — casos históricos indexados.

Execução (a partir da raiz do repositório):
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.utils import timestamp_utc

RAIZ = Path(__file__).resolve().parents[1]
DIR_RELATORIOS = RAIZ / "outputs" / "reports"
DIR_ORDENS = RAIZ / "outputs" / "work_orders"

CORES_ALERTA = {"VERDE": "#27ae60", "AMARELO": "#f39c12", "VERMELHO": "#c0392b"}
MEMBROS_DISPONIVEIS = [
    "splash_zone", "jacket_leg", "deck_beam", "generico", "superestrutura",
]

st.set_page_config(page_title="Offshore Corrosion AI", layout="wide")


# --------------------------------------------------------------------------- #
# Utilitários de apresentação                                                 #
# --------------------------------------------------------------------------- #
def badge(nivel: str) -> str:
    """Chip HTML colorido indicando o nível de alerta."""
    cor = CORES_ALERTA.get(nivel, "#7f8c8d")
    return (
        f'<span style="background:{cor};color:white;padding:2px 12px;'
        f'border-radius:12px;font-weight:600;">{nivel}</span>'
    )


def carregar_imagem_rgb(caminho: str | Path) -> Optional[np.ndarray]:
    img = cv2.imread(str(caminho), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None


# --------------------------------------------------------------------------- #
# Camada de dados (cache curto para refletir novas inspeções)                  #
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=15)
def carregar_relatorios() -> List[Dict]:
    relatorios: List[Dict] = []
    for arq in sorted(DIR_RELATORIOS.glob("*.json")):
        try:
            dados = json.loads(arq.read_text(encoding="utf-8"))
            dados["_arquivo"] = str(arq)
            relatorios.append(dados)
        except (json.JSONDecodeError, OSError):
            continue
    return sorted(relatorios, key=lambda r: r.get("gerado_em_utc", ""), reverse=True)


@st.cache_data(ttl=15)
def carregar_ordens() -> List[Dict]:
    ordens: List[Dict] = []
    for arq in sorted(DIR_ORDENS.glob("*.json")):
        try:
            dados = json.loads(arq.read_text(encoding="utf-8"))
            dados["_arquivo"] = str(arq)
            ordens.append(dados)
        except (json.JSONDecodeError, OSError):
            continue
    return sorted(ordens, key=lambda o: o.get("ordem_servico", {}).get(
        "criada_em_utc", ""), reverse=True)


def salvar_status_aprovacao(caminho_os: str, status: str, responsavel: str) -> None:
    """
    Registra a decisão humana na OS e na cópia embutida do relatório
    correspondente (trilha de auditoria human-in-the-loop).
    """
    registro = {"responsavel": responsavel, "em_utc": timestamp_utc(), "status": status}

    dados = json.loads(Path(caminho_os).read_text(encoding="utf-8"))
    os_data = dados["ordem_servico"]
    numero = os_data.get("numero")
    os_data["status_aprovacao_humana"] = status
    os_data["aprovacao"] = registro
    Path(caminho_os).write_text(
        json.dumps(dados, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    for arq in DIR_RELATORIOS.glob("*.json"):
        try:
            relatorio = json.loads(arq.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        embutida = relatorio.get("ordem_servico")
        if isinstance(embutida, dict) and embutida.get("numero") == numero:
            embutida["status_aprovacao_humana"] = status
            embutida["aprovacao"] = registro
            arq.write_text(
                json.dumps(relatorio, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            break

    st.cache_data.clear()


# --------------------------------------------------------------------------- #
# Componente de fluxo de aprovação                                            #
# --------------------------------------------------------------------------- #
def widget_aprovacao(doc_os: Dict) -> None:
    """Fluxo formal de aprovação/rejeição com registro de responsável."""
    os_d = doc_os["ordem_servico"]
    status = os_d.get("status_aprovacao_humana", "PENDENTE")
    st.markdown(f"Status de aprovação humana: **{status}**")

    if status != "PENDENTE":
        ap = os_d.get("aprovacao", {})
        st.caption(
            f"Decisão registrada por {ap.get('responsavel', '—')} "
            f"em {ap.get('em_utc', '—')}."
        )
        return

    responsavel = st.text_input(
        "Responsável pela decisão (nome/matrícula)",
        key=f"resp_{os_d['numero']}",
    )
    col_aprovar, col_rejeitar, _ = st.columns([1, 1, 3])
    if col_aprovar.button("Aprovar OS", type="primary",
                          key=f"apr_{os_d['numero']}"):
        if not responsavel.strip():
            st.error("Informe o responsável antes de aprovar.")
        else:
            salvar_status_aprovacao(doc_os["_arquivo"], "APROVADA", responsavel.strip())
            st.success("OS aprovada e registrada na trilha de auditoria.")
            st.rerun()
    if col_rejeitar.button("Rejeitar OS", key=f"rej_{os_d['numero']}"):
        if not responsavel.strip():
            st.error("Informe o responsável antes de rejeitar.")
        else:
            salvar_status_aprovacao(doc_os["_arquivo"], "REJEITADA", responsavel.strip())
            st.warning("OS rejeitada — registre a justificativa no sistema corporativo.")
            st.rerun()


# --------------------------------------------------------------------------- #
# Abas                                                                        #
# --------------------------------------------------------------------------- #
def aba_painel() -> None:
    st.header("Painel de Alertas")
    relatorios = carregar_relatorios()
    if not relatorios:
        st.info(
            "Nenhuma inspeção em `outputs/reports`. Execute `python -m src.pipeline` "
            "ou utilize a aba **Nova Inspeção**."
        )
        return

    contagens = {n: sum((r.get("decisao") or {}).get("nivel_alerta") == n
                        for r in relatorios)
                 for n in CORES_ALERTA}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Inspeções registradas", len(relatorios))
    m2.metric("Verde", contagens["VERDE"])
    m3.metric("Amarelo", contagens["AMARELO"])
    m4.metric("Vermelho", contagens["VERMELHO"])

    estruturas = sorted({r.get("estrutura_id", "") for r in relatorios})
    c_estr, c_niveis, c_atualizar = st.columns([2, 3, 1])
    estrutura_sel = c_estr.selectbox("Estrutura", ["Todas"] + estruturas)
    niveis_sel = c_niveis.multiselect(
        "Níveis de alerta", list(CORES_ALERTA), default=list(CORES_ALERTA))
    if c_atualizar.button("Atualizar"):
        st.cache_data.clear()
        st.rerun()

    filtrados = [
        r for r in relatorios
        if (estrutura_sel == "Todas" or r.get("estrutura_id") == estrutura_sel)
        and (r.get("decisao") or {}).get("nivel_alerta") in niveis_sel
    ]

    df = pd.DataFrame([
        {
            "Data/Hora (UTC)": r.get("gerado_em_utc", ""),
            "Estrutura": r.get("estrutura_id", ""),
            "Membro": r.get("membro", ""),
            "Alerta": (r.get("decisao") or {}).get("nivel_alerta", ""),
            "Score Risco": (r.get("decisao") or {}).get("score_risco"),
            "Prazo Limite": (r.get("decisao") or {}).get("prazo_limite") or "—",
        }
        for r in filtrados
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)

    if filtrados:
        rotulos = [
            f"{r.get('gerado_em_utc','')} | {r.get('estrutura_id','')} "
            f"| {(r.get('decisao') or {}).get('nivel_alerta','')}"
            for r in filtrados
        ]
        idx = st.selectbox(
            "Abrir detalhe da inspeção:",
            options=list(range(len(filtrados))),
            format_func=lambda i: rotulos[i],
        )
        if st.button("Abrir detalhe"):
            st.session_state["relatorio_detalhe"] = str(filtrados[idx]["_arquivo"])
            st.rerun()


def ordem_embutida_ok(os_dict) -> bool:
    """Guarda de tipo para a OS embutida no relatório."""
    return isinstance(os_dict, dict) and "numero" in os_dict


def aba_detalhe() -> None:
    st.header("Detalhe da Inspeção")
    relatorios = carregar_relatorios()
    if not relatorios:
        st.info("Nenhuma inspeção disponível.")
        return

    padrao = st.session_state.pop("relatorio_detalhe", None)
    indice_padrao = next(
        (i for i, r in enumerate(relatorios) if r["_arquivo"] == padrao), 0)

    rotulos = [
        f"{r.get('gerado_em_utc','')} | {r.get('estrutura_id','')} | "
        f"{(r.get('decisao') or {}).get('nivel_alerta','')}"
        for r in relatorios
    ]
    idx = st.selectbox("Inspeção:", options=list(range(len(relatorios))),
                       index=indice_padrao, format_func=lambda i: rotulos[i])
    r = relatorios[idx]
    decisao = r.get("decisao") or {}

    st.markdown(
        f"### {r.get('estrutura_id','—')} · membro `{r.get('membro','—')}` "
        f"&nbsp;&nbsp;{badge(decisao.get('nivel_alerta', ''))}",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Score de risco", f"{decisao.get('score_risco', 0):.3f}")
    m2.metric("Prazo limite", decisao.get("prazo_limite") or "—")
    m3.metric("OS emitida", "Sim" if decisao.get("emitir_ordem_servico") else "Não")

    col_img, col_evid = st.columns([3, 2])

    with col_img:
        overlay = (r.get("midia") or {}).get("overlay")
        imagem = carregar_imagem_rgb(overlay) if overlay else None
        if imagem is not None:
            st.image(imagem, caption="Overlay: segmentação sobre imagem realçada "
                                     "(amarelo=leve, laranja=moderada, vermelho=critica)")
        else:
            st.warning("Overlay não localizado para esta inspeção.")

    with col_evid:
        fracoes = ((r.get("segmentacao") or {}).get("fracoes_area")) or {}
        st.subheader("Frações de área")
        serie_area = pd.Series({k.replace("corrosao_", "").title(): v
                                for k, v in fracoes.items()})
        st.bar_chart(serie_area)

        probs = r.get("probabilidade_severidade") or {}
        st.subheader("Probabilidade de severidade")
        st.bar_chart(pd.Series({k.replace("corrosao_", "").title(): v
                                for k, v in probs.items()}))

    with st.expander("Racional técnico auditável", expanded=True):
        for linha in decisao.get("racional_tecnico", []):
            st.markdown(f"- {linha}")
    st.info(f"Ação recomendada: {decisao.get('acao_recomendada', '—')}")

    vizinhos = r.get("vizinhos_historicos") or []
    with st.expander(f"Casos históricos similares (kNN) — {len(vizinhos)}"):
        if vizinhos:
            st.dataframe(pd.DataFrame(vizinhos), use_container_width=True,
                         hide_index=True)
        else:
            st.caption("Sem casos validados no banco vetorial.")

    ordem_embutida = r.get("ordem_servico")
    if ordem_embutida_ok(ordem_embutida):
        with st.expander("Ordem de Serviço associada", expanded=True):
            doc_correspondente = next(
                (doc for doc in carregar_ordens()
                 if doc["ordem_servico"].get("numero")
                 == ordem_embutida.get("numero")),
                None,
            )
            if doc_correspondente:
                widget_aprovacao(doc_correspondente)
            else:
                st.caption("Arquivo da OS não localizado — exibição somente leitura.")
                st.markdown(
                    f"Status: **{ordem_embutida.get('status_aprovacao_humana', 'PENDENTE')}**"
                )


def aba_ordens() -> None:
    st.header("Fila de Ordens de Serviço")
    ordens = carregar_ordens()
    if not ordens:
        st.info("Nenhuma OS emitida. Alertas AMARELO/VERMELHO geram OS automaticamente.")
        return

    df = pd.DataFrame([
        {
            "Número": d["ordem_servico"].get("numero"),
            "Prioridade": d["ordem_servico"].get("prioridade"),
            "Tipo": d["ordem_servico"].get("tipo_manutencao"),
            "Estrutura": (d["ordem_servico"].get("ativo") or {}).get("estrutura_id"),
            "Janela Planejada": d["ordem_servico"].get("janela_planejada") or "—",
            "Status": d["ordem_servico"].get("status_aprovacao_humana", "PENDENTE"),
        }
        for d in ordens
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)

    selecionada = st.selectbox(
        "Selecionar OS:",
        options=list(range(len(ordens))),
        format_func=lambda i: ordens[i]["ordem_servico"].get("numero", ""),
    )
    doc = ordens[selecionada]
    os_d = doc["ordem_servico"]
    c1, c2 = st.columns([2, 1])
    with c1:
        st.json(doc)
    with c2:
        st.subheader("Decisão humana")
        widget_aprovacao(doc)


@st.cache_resource(show_spinner=False)
def obter_pipeline():
    from src.pipeline import CorrosionInspectionPipeline

    return CorrosionInspectionPipeline(config_path=RAIZ / "configs" / "config.yaml")


def aba_nova_inspecao() -> None:
    st.header("Nova Inspeção")
    st.caption("Executa o pipeline ponta a ponta: pré-processamento, segmentação, "
               "embedding, busca vetorial e decisão de alerta.")

    arquivo = st.file_uploader("Imagem da inspeção", type=["jpg", "jpeg", "png"])
    c1, c2, c3, c4 = st.columns([2, 2, 1, 2])
    estrutura = c1.text_input("ID da estrutura", value="PLAT-A")
    membro = c2.selectbox("Membro estrutural", MEMBROS_DISPONIVEIS)
    data = c3.date_input("Data da inspeção")
    top_k = c4.slider("Casos similares (kNN)", 1, 20, 5)

    if arquivo is None:
        st.info("Faça o upload de uma imagem para executar a inspeção.")
        return

    if st.button("Executar inspeção", type="primary"):
        buffer = np.frombuffer(arquivo.getvalue(), dtype=np.uint8)
        imagem = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if imagem is None:
            st.error("Não foi possível decodificar a imagem.")
            return

        try:
            pipeline = obter_pipeline()
        except Exception as exc:  # dependências ausentes, p.ex.
            st.error(f"Falha ao inicializar o pipeline: {exc}")
            return

        with st.spinner("Processando inspeção..."):
            try:
                relatorio = pipeline.inspect(
                    imagem,
                    structure_id=estrutura.strip() or "SEM-ID",
                    member_type=membro,
                    inspection_date=data.isoformat(),
                    top_k=top_k,
                    issue_order=True,
                )
            except Exception as exc:
                st.error(f"Falha durante a inspeção: {exc}")
                return

        decisao = relatorio.get("decisao") or {}
        st.success("Inspeção processada e relatório salvo em `outputs/reports`.")
        st.markdown(
            f"### Resultado: &nbsp;{badge(decisao.get('nivel_alerta', ''))}",
            unsafe_allow_html=True,
        )

        overlay = (relatorio.get("midia") or {}).get("overlay")
        imagem_overlay = carregar_imagem_rgb(overlay) if overlay else None
        if imagem_overlay is not None:
            st.image(imagem_overlay, use_container_width=True)

        if not (relatorio.get("segmentacao") or {}).get("modelo_treinado", False):
            st.warning(
                "U-Net sem checkpoint treinado: as máscaras exibidas são "
                "aleatórias (modo demonstração). Treine via `src.models.train`."
            )

        st.json(decisao)


def aba_base_vetorial() -> None:
    st.header("Base Vetorial — Casos Históricos")
    try:
        from src.embeddings import CorrosionVectorStore

        loja = CorrosionVectorStore(
            persist_directory=RAIZ / "outputs" / "chroma_db",
            collection_name="corrosao_cases",
        )
    except Exception as exc:
        st.warning(f"Banco vetorial indisponível ({exc}). Instale chromadb ou "
                   "execute o pipeline antes.")
        return

    total = loja.count()
    m1, m2 = st.columns(2)
    m1.metric("Casos indexados", total)
    m2.metric("Coleção", "corrosao_cases")

    if total == 0:
        st.info("Popule a base indexando inspeções validadas por engenheiros "
                "(`CorrosionVectorStore.add_case`).")
        return

    amostra = loja.collection.get(limit=min(total, 100),
                                  include=["metadatas"]) or {}
    metadados = amostra.get("metadatas") or []
    if metadados:
        st.dataframe(pd.DataFrame(metadados), use_container_width=True,
                     hide_index=True)


# --------------------------------------------------------------------------- #
# Layout principal                                                            #
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("Offshore Corrosion AI — Gestão de Integridade")

    with st.sidebar:
        st.subheader("Legenda de alertas")
        st.markdown(f"{badge('VERDE')} Monitoramento contínuo", unsafe_allow_html=True)
        st.markdown(f"{badge('AMARELO')} Preventiva ≤ 60 dias", unsafe_allow_html=True)
        st.markdown(f"{badge('VERMELHO')} Reparo emergencial imediato",
                    unsafe_allow_html=True)
        st.divider()
        st.caption(
            "PoC — toda OS requer aprovação humana conforme gestão de mudança "
            "(PTW/MOC). Não substitui inspeções NDT certificadas."
        )

    painel, detalhe, ordens_tab, nova, vetor = st.tabs([
        "Painel de Alertas",
        "Detalhe da Inspeção",
        "Ordens de Serviço",
        "Nova Inspeção",
        "Base Vetorial",
    ])
    with painel:
        aba_painel()
    with detalhe:
        aba_detalhe()
    with ordens_tab:
        aba_ordens()
    with nova:
        aba_nova_inspecao()
    with vetor:
        aba_base_vetorial()


if __name__ == "__main__":
    main()
