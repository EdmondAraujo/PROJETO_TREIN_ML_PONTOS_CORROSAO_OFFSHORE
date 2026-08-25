# PROJETO_TREIN_ML_PONTOS_CORROSAO_OFFSHORE

**Offshore Corrosion AI — Sistema ponta a ponta de detecção e predição de severidade de corrosão em estruturas metálicas offshore industriais**, combinando Visão Computacional clássica (OpenCV), Aprendizado Profundo (PyTorch), Bancos de Dados Vetoriais (ChromaDB) e um motor de regras para automação de ordens de serviço.

> **Natureza do projeto:** Pesquisa & Desenvolvimento / Prova de Conceito (PoC). Não substitui inspeções certificadas por engenheiros (NDT/UT/MT) nem os requisitos normativos aplicáveis (API RP 2A, ISO 12944, ISO 8501, DNV-RP-C206). O sistema opera no paradigma *human-in-the-loop*: toda decisão crítica é validada por engenharia humana antes da execução.

---

## 1. Resumo Executivo

A corrosão é uma das principais causas de degradação de ativos offshore, impactando integridade estrutural, disponibilidade operacional e custos de manutenção. Este projeto propõe um pipeline automatizado que:

1. **Pré-processa** imagens e frames de vídeo adquiridos em ambientes marítimos adversos (névoa salina, iluminação variável, reflexo especular na água);
2. **Segmenta e classifica** regiões corroídas em três níveis de severidade — *Leve*, *Moderada* e *Crítica* — por meio de uma U-Net multi-classe;
3. **Extrai embeddings** visuais das áreas afetadas e os indexa em um banco vetorial, permitindo busca por similaridade contra casos históricos validados por engenheiros;
4. **Dispara alertas e ordens de serviço** (verde/amarelo/vermelho) via motor de regras auditável, integrável a ERPs corporativos (SAP PM, Maximo, etc.).

## 2. Problema de Pesquisa

| Desafio | Manifestação | Mitigação proposta |
|---|---|---|
| Degradação óptica marítima | Névoa salina, spray, bruma reduz contraste e satura canais azuis | White balance (gray-world), remoção de haze via Dark Channel Prior |
| Iluminação não controlada | Sol rasante, sombras de superestrutura, reflexos da água | CLAHE no canal L (LAB), aumento de dados fotométrico |
| Texturas sutis de falha | Pitting incipiente, descamação, bolhas de tinta | Filtragem bilateral (preserva bordas/textura) + segmentação densa |
| Escassez de rótulos | Corrosão exige anotação especializada | Pseudo-labeling semi-automático + revisão humana (CVAT/Label Studio) |
| Decisão de manutenção | Subjetividade na priorização de reparos | Motor de regras explicável + consenso kNN sobre histórico validado |

### 2.1 Taxonomia de Severidade

| Classe | ID | Definição técnica | Critério visual |
|---|---|---|---|
| Fundo | 0 | Metal íntegro / pintura saudável | Sem anomalias relevantes |
| **Leve** | 1 | Oxidação superficial (flash rust, tinta desgastada) | Manchas alaranjadas sem perda de espessura |
| **Moderada** | 2 | Descamação (scaling), início de pitting, bolhas | Lascas de tinta, crosta aderente, microcrateras |
| **Crítica** | 3 | Perda de seção estrutural, pitting profundo | Crosta laminar destacada, perfurações visíveis, deformação |

## 3. Arquitetura da Solução

```mermaid
flowchart LR
    A["Imagens / Vídeo<br>(ex.: Singapore Maritime Dataset,<br>ROV, drones, câmeras fixas)"] --> B["Fase 1 — Pré-processamento OpenCV<br>WB · Haze Removal · Bilateral · CLAHE"]
    B --> C["Fase 2 — U-Net (PyTorch)<br>máscara: leve / moderada / crítica"]
    B --> E["Fase 3 — Extrator de Embeddings<br>ResNet50 (penúltima camada, 2048-d)"]
    C --> F["Frações de área por severidade<br>+ probabilidades de classe"]
    E --> G["Vector DB (ChromaDB)<br>casos históricos validados<br>pela engenharia"]
    F --> H["Fase 4 — Motor de Regras<br>score de risco + consenso kNN"]
    G --> H
    H --> I{"Nível de Alerta"}
    I -->|"VERDE"| J["Monitoramento contínuo"]
    I -->|"AMARELO"| K["Manutenção preventiva ≤ 60 dias<br>(tratamento de superfície + pintura)"]
    I -->|"VERMELHO"| L["OS imediata — reparo corretivo<br>emergencial (soldagem / troca de chapa)"]
    J & K & L --> M["JSON → ERP / E-mail / Dashboard"]
    M -.feedback de validação.-> G
```

O laço de feedback (linha tracejada) é essencial: cada inspeção validada por um engenheiro retorna ao banco vetorial como novo caso de referência, melhorando continuamente o consenso histórico (*case-based reasoning*).

## 4. Estrutura do Repositório

```
offshore-corrosion-ai/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── config.yaml            # hiperparâmetros, thresholds e caminhos
├── data/                      # (não versionado) imagens + máscaras
│   ├── train/{images,masks}/
│   └── val/{images,masks}/
├── amostras/                  # imagens de exemplo para demonstração
├── src/
│   ├── utils.py               # seeds, device, JSON, config
│   ├── preprocessing/
│   │   └── preprocessor.py    # FASE 1 — OpenCV
│   ├── models/
│   │   ├── dataset.py         # FASE 2 — Dataset customizado
│   │   ├── unet.py            # FASE 2 — arquitetura U-Net
│   │   ├── metrics.py         # FASE 2 — IoU / Dice / acurácia
│   │   └── train.py           # FASE 2 — loop treino/validação
│   ├── embeddings/
│   │   ├── extractor.py       # FASE 3 — penúltima camada → vetor
│   │   └── vector_store.py    # FASE 3 — ChromaDB (indexação/busca)
│   ├── alerts/
│   │   ├── engine.py          # FASE 4 — regras verde/amarelo/vermelho
│   │   └── work_orders.py     # FASE 4 — geração e despacho de OS
│   └── pipeline.py            # integração ponta a ponta
├── dashboard/
│   └── app.py                 # camada de visualização (Streamlit)
├── examples/
│   ├── run_preprocessing_demo.py
│   └── simulate_alerts.py
├── scripts/
│   ├── gerar_assets_readme.py   # regenera as figuras das fases (docs/assets)
│   ├── semear_dados_demo.py     # popula outputs/ com dados de demonstração
│   └── capturar_dashboard.py    # screenshots reais do dashboard (Playwright)
├── docs/
│   └── assets/                  # figuras e screenshots referenciados no README
└── outputs/                     # (não versionado) relatórios, OS, índice vetorial
```

## 5. Metodologia Detalhada

### 5.1 Fase 1 — Aquisição e Pré-processamento (`src/preprocessing/preprocessor.py`)

Imagens offshore sofrem de **espalhamento atmosférico** (modelo físico de dispersão single-scattering), o que reduz contraste local e desloca o balanço de cores para tons frios. O pipeline aplica, em ordem:

1. **White Balance (Gray-World):** equaliza as médias dos canais B/G/R, corrigindo a dominância azul-esverdeada do ambiente marinho;
2. **Remoção de névoa (Dark Channel Prior)** *(opcional)*: estima a luz atmosférica `A` e a transmissão `t(x)` segundo He et al. (2009), restaurando contraste em cenas com bruma salina;
3. **Filtragem bilateral:** suaviza ruído de sensor/JPEG preservando bordas — crítico porque a textura do *pitting* é informação discriminativa; o filtro gaussiano simples borraria exatamente os gradientes de interesse;
4. **CLAHE no canal L (LAB):** equalização adaptativa com limitação de clipe, realçando texturas de ferrugem sob sombra/sol rasante sem amplificar ruído cromático;
5. **Redimensionamento + normalização ImageNet:** compatibilidade com backbones pré-treinados (transfer learning).

Saída dupla: tensor CHW `float32` normalizado (entrada das redes) e imagem uint8 realçada (visualização/auditoria).

![Fase 1 — pré-processamento offshore](docs/assets/fase1_preprocessamento.png)
*Figura 1 — Execução real do pipeline (`examples/run_preprocessing_demo.py`): cena offshore adversa simulada (esquerda: névoa salina, reflexo especular e ruído) vs. saída gray-world WB + filtragem bilateral + CLAHE (direita).*

### 5.2 Fase 2 — Segmentação e Classificação (`src/models/`)

**Arquitetura:** U-Net clássica (encoder-decoder com skip connections), cabeça de saída com **4 canais** (fundo + 3 severidades). A segmentação multi-classe resolve simultaneamente *detecção* (localização por pixel) e *classificação de severidade* (canal ativado), evitando erros acumulados de pipelines de dois estágios. Alternativas avaliadas na literatura: DeepLabV3+ (ATR), YOLOv8-seg (tempo real) e Máscaras Transformer (SOTA, custo alto).

**Função de perda:** `CrossEntropy ponderada + Soft Dice` — a CE lida com desbalanceamento extremo (corrosão crítica ≪ fundo) e o Dice otimiza diretamente a métrica de sobreposição regional.

**Métricas:** mIoU (foreground), Dice/F1 por classe, acurácia global por pixel, recall da classe *Crítica* (métrica de segurança prioritária — falso negativo é o erro mais caro).

![Fase 2 — arquitetura U-Net](docs/assets/fase2_arquitetura_unet.png)
*Figura 2 — Arquitetura U-Net multi-classe implementada em `src/models/unet.py`: encoder-decoder com skip connections e cabeça de 4 canais (fundo, leve, moderada, crítica).*

### 5.3 Fase 3 — Embeddings e Vector DB (`src/embeddings/`)

A penúltima camada de uma CNN (pooling global após o backbone ResNet50) produz um **embedding de 2048 dimensões** que codifica semanticamente o padrão visual da corrosão (textura, morfologia, crominância). Com normalização L2, a similaridade de cosseno entre dois vetores mede a proximidade visual entre inspeções.

Utilidade prática — **Case-Based Reasoning (CBR)**:
- Nova inspeção → embedding → consulta kNN no ChromaDB (coleção com espaço cosseno);
- Retorno: casos históricos **validados por engenheiros humanos**, com nível de alerta confirmado, membro da estrutura e data;
- O consenso dos vizinhos funciona como "segunda opinião" estatística sobre a predição da rede, aumentando robustez e auditabilidade.

Metadados indexados: `structure_id`, `member_type`, `inspection_date`, `severity_label`, `alert_level`, `engineer_validated`.

![Fase 3 — busca vetorial](docs/assets/fase3_busca_vetorial.png)
*Figura 3 — Busca kNN cosseno de uma nova inspeção contra o histórico validado (`scripts/gerar_assets_readme.py`): similaridades por caso, cores por nível de alerta e linha do limiar de consenso (0,60).*

### 5.4 Fase 4 — Motor de Alertas (`src/alerts/`)

Score de risco composto (todos os fatores documentados no racional de cada decisão):

```
risk = w_membro × (0,45·P(moderada) + 1,0·P(crítica)
                 + 0,30·Área(moderada) + 1,5·Área(crítica))
```

com **escalonação monotônica** (nunca reduz gravidade) baseada em: fração de área crítica ≥ 3%, consenso kNN ≥ 60% ou risco ≥ limiar.

| Alerta | Condição típica | Ação automatizada | SLA |
|---|---|---|---|
| 🟢 **Verde (Leve)** | Predomínio de oxidação superficial | Monitoramento contínuo na próxima rotina | — |
| 🟡 **Amarelo (Moderado)** | Descamação/pitting incipiente | OS de manutenção **preventiva**: tratamento de superfície + pintura | **≤ 60 dias** |
| 🔴 **Vermelho (Crítico)** | Perda de seção / risco de falha | **OS imediata** — reparo corretivo emergencial (soldagem/troca de chapa) | **Imediato** |

Pesos por criticidade do membro: `splash_zone` 1,25 · `jacket_leg` 1,20 · `deck_beam` 1,10 · `generico` 1,00 · `superestrutura` 0,95.

![Fase 4 — motor de alertas](docs/assets/fase4_alertas.png)
*Figura 4 — Saída auditável do motor de regras (`examples/simulate_alerts.py`) sobre os três cenários de demonstração: score de risco, nível atribuído, prazos e gatilhos de escalonamento.*

### 5.5 Camada de Visualização — Dashboard (`dashboard/app.py`)

O núcleo do sistema é *headless* por design (motor de regras → JSON → ERP). O dashboard Streamlit é a **interface humana de supervisão**, consumindo exclusivamente os artefatos persistidos (`outputs/reports`, `outputs/work_orders`, mídias de overlay) — sem acoplamento com o motor de decisão, preservando auditabilidade:

| Aba | Função |
|---|---|
| **Painel de Alertas** | KPIs por nível (verde/amarelo/vermelho), filtros por estrutura/nível, tabela consolidada das inspeções |
| **Detalhe da Inspeção** | Overlay da máscara sobre a imagem realçada, frações de área, probabilidades de severidade, racional técnico auditável e casos kNN similares |
| **Ordens de Serviço** | Fila de OS com fluxo formal de **aprovação human-in-the-loop** (responsável + timestamp gravados na trilha de auditoria) |
| **Nova Inspeção** | Upload de imagem executando o pipeline ponta a ponta em tempo real |
| **Base Vetorial** | Estatísticas e amostra dos casos históricos validados no ChromaDB |

O pipeline (`src/pipeline.py`) persiste automaticamente, junto a cada relatório, o **overlay colorido da segmentação** (amarelo = leve, laranja = moderada, vermelho = crítica) em `outputs/reports/media/`, que alimenta as visualizações do painel.

```bash
streamlit run dashboard/app.py
```

**Capturas de tela reais** (geradas via Chromium headless — `scripts/capturar_dashboard.py` — sobre os dados de demonstração de `scripts/semear_dados_demo.py`):

![Dashboard — Painel de Alertas](docs/assets/dashboard_painel.png)
*Figura 5 — Painel de Alertas: KPIs por nível, filtros por estrutura e tabela consolidada das inspeções.*

![Dashboard — Detalhe da Inspeção](docs/assets/dashboard_detalhe.png)
*Figura 6 — Detalhe da inspeção: overlay da segmentação sobre a imagem, frações de área, probabilidades de severidade e racional técnico auditável.*

![Dashboard — Ordens de Serviço](docs/assets/dashboard_ordens.png)
*Figura 7 — Fila de ordens de serviço com o fluxo de aprovação human-in-the-loop (responsável + timestamp gravados na trilha de auditoria).*

> As capturas das abas *Nova Inspeção* e *Base Vetorial* estão também em `docs/assets/` (`dashboard_nova_inspecao.png`, `dashboard_base_vetorial.png`).

## 6. Dataset e Estratégia de Anotação

- **Fonte primária:** [Singapore Maritime Dataset](https://www.kaggle.com/datasets) (Prasad et al., NTU Singapore) como fonte de cenários marítimos; frames contendo estruturas metálicas são extraídos e curados.
- **Anotação:** máscaras PNG 8-bit com valores `{0,1,2,3}` produzidas em CVAT ou Label Studio (polígonos → máscara), revisadas por engenheiro naval/offshore.
- **Divisão:** 70/15/15 (treino/val/teste) **estratificada por estrutura** para evitar vazamento de ativo (mesma chapa aparecendo em dois splits).
- **Aumento de dados (apenas treino):** flips, translação/rotação/escala (Affine), variação fotométrica (brilho/contraste/matiz/saturação), ruído gaussiano — simulando variabilidade de câmera e clima.

## 7. Instalação

```bash
git clone https://github.com/EdmondAraujo/PROJETO_TREIN_ML_PONTOS_CORROSAO_OFFSHORE.git
cd PROJETO_TREIN_ML_PONTOS_CORROSAO_OFFSHORE
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

Requisitos: Python ≥ 3.9, CUDA opcional (CPU funcional para PoC).

## 8. Uso Rápido

```bash
# Fase 1 — demonstração de pré-processamento (gera imagem sintética offshore)
python examples/run_preprocessing_demo.py

# Fase 2 — treinamento da U-Net (requer dataset anotado em data/)
python -m src.models.train ^
    --train-images data/train/images --train-masks data/train/masks ^
    --val-images   data/val/images   --val-masks   data/val/masks ^
    --epochs 100 --batch-size 8 --out-dir runs/unet_corrosion

# Fase 4 — simulação do motor de alertas e emissão de OS (mock ERP/e-mail)
python examples/simulate_alerts.py

# Camada de visualização — dashboard de gestão de integridade
streamlit run dashboard/app.py

# Regenerar todas as figuras/screenshots do README (docs/assets/)
python scripts/gerar_assets_readme.py
python scripts/semear_dados_demo.py
python scripts/capturar_dashboard.py   # requer playwright + chromium

# Pipeline ponta a ponta (imagem → relatório JSON → OS)
python -m src.pipeline --imagem amostras/inspecao.jpg --estrutura PLAT-A --membro splash_zone
```

> Execute sempre a partir da raiz do repositório (imports do pacote `src`).

## 9. Métricas e Critérios de Aceitação (PoC)

| Métrica | Alvo mínimo | Justificativa |
|---|---|---|
| mIoU foreground (val) | ≥ 0,60 | Segmentação utilizável para triagem |
| Recall classe Crítica | ≥ 0,85 | Prioridade de segurança (falso negativo caro) |
| Precisão classe Crítica | ≥ 0,70 | Evitar OS desnecessárias (custo de parada) |
| Latência por frame (GPU) | ≤ 300 ms | Compatível com rotinas de inspeção em vídeo |
| Concordância com especialista (kNN) | ≥ 80% top-5 | Validar CBR antes de automação plena |

## 10. Roadmap de P&D

1. **Q1 — Dados:** coleta/curação SMDS + captura própria; protocolo de anotação; baseline estatístico de classes;
2. **Q2 — Modelos:** baseline U-Net → ablation (DeepLabV3+, YOLOv8-seg, encoders pré-treinados); TTA e ensemble;
3. **Q3 — Recuperação:** calibração do espaço vetorial (fine-tuning com triplet loss); integração ChromaDB/Qdrant; dashboard;
4. **Q4 — Piloto:** deploy edge (Jetson) em unidade offshore; human-in-the-loop; auditoria de decisões; preparação para classificação técnica (certificação).

## 11. Limitações e Considerações

- Domínio visual varia com geografia, biologia marinha (biofouling) e tipo de revestimento — retraining periódico é esperado;
- Área segmentada ≠ perda de espessura real; correlação com medições UT é obrigatória para decisão estrutural final;
- O motor de regras é **explicável e determinístico** por projeto (auditabilidade regulatória), mas seus limiares devem ser calibrados com dados históricos da operadora;
- Toda ordem de serviço gerada automaticamente requer aprovação humana conforme gestão de mudança (PTW/MOC) da instalação.

## 12. Referências

1. Ronneberger, O. et al. **U-Net: Convolutional Networks for Biomedical Image Segmentation**. MICCAI, 2015.
2. He, K. et al. **Deep Residual Learning for Image Recognition**. CVPR, 2016.
3. He, K.; Sun, J.; Tang, X. **Single Image Haze Removal Using Dark Channel Prior**. IEEE TPAMI, 2011.
4. Zuiderveld, K. **Contrast Limited Adaptive Histogram Equalization**. Graphics Gems IV, 1994.
5. Tomasi, C.; Manduchi, R. **Bilateral Filtering for Gray and Color Images**. ICCV, 1998.
6. Johnson, J.; Douze, M.; Jégou, H. **Billion-scale Similarity Search with FAISS**. IEEE Transactions on Big Data, 2017.
7. Prasad, D. K. et al. **Singapore Maritime Dataset** (NTU Singapore), 2017.
8. ISO 12944 (pintura industrial) · ISO 8501 (preparação de superfície) · API RP 2A-WSD (estruturas fixas offshore).

## 13. Como Citar

```bibtex
@misc{offshore_corrosion_ai_2026,
  title  = {PROJETO\_TREIN\_ML\_PONTOS\_CORROSAO\_OFFSHORE: Sistema Ponta a Ponta de
            Detec{\c{c}}{\~a}o e Predi{\c{c}}{\~a}o de Severidade de Corros{\~a}o Offshore},
  author = {Edmond Araujo},
  year   = {2026},
  url    = {https://github.com/EdmondAraujo/PROJETO_TREIN_ML_PONTOS_CORROSAO_OFFSHORE},
  note   = {Prova de conceito — Computer Vision + Deep Learning + Vector DB}
}
```

---

**Licença:** a definir (sugestão: MIT para código; dados permanecem sob licença de suas fontes originais).
