# Plano de execução — Fase 4

Criado em 28/11/2026 a partir do enunciado `IADT - Fase 4 - Tech challenge.pdf`. Estado vigente: ORG-01, ORG-02 e DAT-01 concluídas; demais tarefas pendentes (NUV-01 bloqueada por dependência externa). Este documento controla o trabalho da Fase 4. Uma tarefa só muda para concluída após satisfazer seus critérios de aceite e registrar evidência abaixo. Não marque uma implementação parcial como concluída.

## Escopo do enunciado

Monitoramento contínuo de pacientes com dados multimodais (áudio, vídeo e texto), evoluindo o assistente médico da Fase 3:

1. **Análise de vídeo** — processar vídeos clínicos (fisioterapia/cirurgias), detectar movimentos/eventos fora do padrão com OpenPose e YOLOv8, gerar relatórios de desvios.
2. **Análise de áudio** — processar gravações de consultas, detectar alterações vocais (fadiga, disartria), transcrever com Azure Speech to Text e analisar termos/sentimentos com Azure Text Analytics.
3. **Detecção de anomalias** — séries temporais de sinais vitais, evolução de prescrições e padrões de movimentação; alertas automáticos à equipe médica.
4. **Nuvem** — integrar serviços gerenciados (Azure Cognitive Services).
5. **Entregáveis** — código-fonte, relatório técnico (fluxo multimodal, modelos por tipo de dado, resultados e exemplos de anomalias), vídeo de até 15 min no YouTube/Vimeo demonstrando processamento, anomalias, integração Azure e fluxo de alerta.

Datasets sugeridos pelo enunciado: PhysioNet (https://physionet.org/) e AudioSet (https://research.google.com/audioset/).

## Relação com a Fase 3

A Fase 4 é evolução do assistente médico, não repetição. Reutilizar da Fase 3, quando fizer sentido e sem acoplamento rígido:

- Prontuários em SQLite e contexto do paciente (`fase3/src/medical_assistant/clinical/`);
- Padrão de revisão humana persistida e auditoria correlacionada (`fase3/src/medical_assistant/safety/`);
- Estrutura de pacotes, dois ambientes virtuais e convenção de evidências por `run_id`;
- Princípio: dados sintéticos, sem dados reais de pacientes; alertas são rascunhos que exigem revisão, nunca diagnóstico automático.

Decisão registrada em ORG-01 (30/11/2026): a Fase 4 vive em `fase4/` como projeto independente, com dados próprios. Contratos e padrões da Fase 3 podem ser consultados/reutilizados por cópia ou adaptação, mas sem importar `fase3/data/` operacional nem depender dos pesos FT-11.

## Fluxo de dependências

```text
ORG-01 ─┬─ DAT-01 ─ DAT-02 ─ DAT-03 ─┬─ AUD-01 ─ AUD-02 ─ AUD-03 ─┐
        │                          ├─ VID-01 ─ VID-02 ─ VID-03 ─┤
        │                          └─ ANO-01 ─ ANO-02 ─ ANO-03 ─┼─ INT-01 ─ INT-02 ─ ENT-01
        └─ NUV-01 ──────────────────────────────────────────────┘
```

## Regras de acompanhamento

- Status permitido: `PENDENTE`, `EM ANDAMENTO`, `BLOQUEADA`, `CONCLUÍDA`.
- Cada tarefa registra data, comando/ambiente, resultado e caminhos dos artefatos. Falhas também são evidência.
- Só uma tarefa fica `EM ANDAMENTO` por vez.
- Alterações que revelem requisito adicional viram nova tarefa; não ampliam silenciosamente a atual.
- Dados, resultados e pesos não devem conter dados pessoais. Versionar dados sintéticos pequenos e metadados; manter pesos grandes, credenciais e logs fora do Git.
- Serviços Azure exigem credenciais reais (NUV-01). O desenvolvimento não pode depender delas: prever adaptadores/mock para testes e desenvolvimento local, com a integração real validada separadamente.
- Modelos pesados (OpenPose, YOLOv8) devem ter origem, versão e licença registradas no manifesto, como na Fase 3.
- Vídeos e áudios de pacientes são dados sensíveis: usar apenas material sintético, público com licença compatível ou gerado para o projeto.

## Tarefas

### ORG-01 — Documentar objetivos, módulos e status

**Status:** CONCLUÍDA

**Objetivo:** criar a estrutura inicial de `fase4/` (README, AGENTS.md, PROPOSTA.md com o enunciado, este plano) e inventariar o que será reutilizado da Fase 3.

**Aceite:** README descreve escopo, limitações e comandos; AGENTS.md define responsabilidades e regras de atualização; PROPOSTA.md preserva o enunciado; decisão sobre reutilização da Fase 3 registrada neste plano.

**Evidência (30/11/2026):** criados `PROPOSTA.md` (enunciado transcrito do PDF), `README.md`, `AGENTS.md` e este plano. Decisão registrada na seção "Relação com a Fase 3": projeto independente em `fase4/`, sem dependência dos pesos FT-11 nem dos dados operacionais da Fase 3.

### ORG-02 — Reproduzir ambiente mínimo

**Status:** CONCLUÍDA

**Objetivo:** validar instalação limpa das dependências de cada trilha (áudio, vídeo, anomalias, nuvem) e documentar versões de Python, bibliotecas e hardware (CPU/GPU).

**Aceite:** comandos de instalação reproduzíveis por trilha; inventário de versões; limitações de hardware documentadas (análise de vídeo pode exigir GPU ou amostragem de frames). Não adicionar dependências não utilizadas.

**Evidência (30/11/2026):** `.venv` criada com Python 3.14.4 via `python3.14 -m venv --without-pip` + bootstrap de pip (`ensurepip` ausente no sistema; `apt install python3.14-venv` requer sudo). Instalados numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, pytest 9.2.0 — importação verificada. `requirements.txt` contém apenas a stack científica base (trilhas DAT/ANO); dependências de áudio/vídeo/Azure ficam para as tarefas correspondentes, quando os modelos forem escolhidos. Hardware: nenhuma GPU detectada nesta sessão (`nvidia-smi`/`rocminfo` indisponíveis); limitação registrada no README. Comandos documentados no README e neste plano.

### DAT-01 — Amostras determinísticas de datasets externos

**Status:** CONCLUÍDA

**Objetivo:** baixar e curar amostras pequenas e reproduzíveis de PhysioNet (sinais vitais) e AudioSet (áudio), registrando URL, revisão, licença, hash e seed.

**Aceite:** manifestos com proveniência e licença; dados brutos grandes fora do Git; amostras pequenas versionáveis; nenhum dado pessoal.

**Evidência (30/11/2026):** quatro fontes obtidas e documentadas em `docs/DADOS_EXTERNOS.md` com `manifest.json` por fonte e SHA-256:

- **PhysioNet Fantasia** (ODC-By 1.0, DOI 10.13026/C2RG61): subconjunto `heartbeat.tar.gz` com 10 séries de intervalo interbatimentos (~2h cada) — base real para sinais vitais;
- **Saarbrücken Voice Database** (CC BY 4.0, Zenodo 10.5281/zenodo.16874898): `Dysarthrophonie.zip` (137 MB), `Morbus Parkinson.zip` (5 MB), `Amyotrophe Lateralsklerose.zip` (14 MB) — voz patológica real; `healthy.zip` (5,7 GB) não baixado, controle vem do LibriSpeech; metadados com dados pessoais permanecem locais;
- **LibriSpeech dev-clean** (CC BY 4.0, OpenSLR S12): tarball 338 MB como controle de voz saudável;
- **AudioSet** (CC BY 4.0): apenas metadados (`eval_segments.csv` 20.371 segmentos + ontologia 527 classes). **O áudio não foi obtido**: AudioSet não distribui áudio e o download via YouTube viola os Termos de Serviço (confirmado pela equipe Google). Áudio real coberto por Saarbrücken + LibriSpeech.

Dados brutos (~480 MB) fora do Git; `.gitignore` ganhou bloco `fase4/**` com exceções para manifestos, hashes e amostras pequenas (séries RR, CSVs de metadados). Áudio Saarbrücken está em `.nsp` — conversão para WAV é tarefa de AUD-01.

### DAT-02 — Gerar dados multimodais sintéticos

**Status:** PENDENTE

**Objetivo:** criar gerador reproduzível de: séries temporais de sinais vitais (normais e anômalas), prescrições com evolução, sessões de "movimentação" simuladas e áudios/textos de consulta sintéticos com alterações vocais indicadas.

**Aceite:** seed fixa; mesma estrutura em clone novo; ground truth de anomalias registrado para avaliação; dados versionáveis por serem pequenos/sintéticos.

### DAT-03 — Definir splits e protocolo de avaliação

**Status:** PENDENTE

**Objetivo:** separar dados de desenvolvimento, validação e teste sem vazamento, com ground truth de anomalias apenas no teste reservado.

**Aceite:** manifesto com distribuições; teste reservado não consumido no desenvolvimento; métricas de detecção definidas antes de rodar modelos (precisão/recall por tipo de anomalia).

### DAT-04 — Receber e catalogar sessões de fisioterapia simuladas

**Status:** BLOQUEADA (dependência humana: gravação por voluntário)

**Objetivo:** receber os vídeos gravados conforme `docs/PROTOCOLO_GRAVACAO_VIDEO.md`, armazená-los em `data/external/simulated_video/raw/` e catalogar no manifesto com ground truth de correto/desvio.

**Aceite:** vídeos no diretório local (fora do Git); `manifest.json` registra data, movimentos, desvios executados e mapeamento série→rótulo; protocolo de gravação entregue ao voluntário.

**Evidência (02/12/2026):** protocolo criado em `docs/PROTOCOLO_GRAVACAO_VIDEO.md` com movimentos, desvios, nomenclatura e consentimento. Gravação delegada a voluntário — aguardando arquivos.

### NUV-01 — Obter credenciais e recursos Azure

**Status:** BLOQUEADA (dependência externa/humana)

**Objetivo:** provisionar Speech to Text, Text Analytics e demais serviços necessários; registrar nomes de recursos, regiões e custo estimado.

**Aceite:** credenciais disponíveis via variáveis de ambiente/segredos locais (nunca no Git); chamada mínima real a cada serviço documentada; plano de custo registrado. Enquanto bloqueada, AUD-02/AUD-03 usam adaptador alternativo.

### AUD-01 — Pipeline de áudio local

**Status:** PENDENTE

**Objetivo:** implementar ingestão de áudio, transcrição e extração de características vocais (prosódia, pausas, energia) com stack local determinística, isolada do Azure.

**Aceite:** pipeline processa amostras de DAT-01/DAT-02; saída padronizada (transcrição, features, timestamps); testes com áudio sintético; falhas de formato registradas.

### AUD-02 — Adaptador Azure Speech to Text e Text Analytics

**Status:** PENDENTE

**Depende de:** AUD-01 e NUV-01 (com fallback de mock).

**Objetivo:** implementar adaptadores que substituem a transcrição/análise local pelos serviços Azure quando credenciais existem, mantendo o mesmo contrato de saída.

**Aceite:** mesmo formato de saída nos dois backends; testes com mocks de rede; chamada real registrada como evidência quando NUV-01 concluir; custo por chamada registrado.

### AUD-03 — Detecção de alterações vocais

**Status:** PENDENTE

**Objetivo:** detectar indicadores de fadiga/disartria/dificuldade respiratória a partir das features de AUD-01/02, com relatório de evidências (trechos, timestamps, termos críticos).

**Aceite:** avaliável contra ground truth de DAT-03; relatório indica trecho/feature que motivou o alerta; sem diagnóstico automático — resultado é sinal para revisão.

### VID-01 — Pipeline de vídeo e extração de frames/pose

**Status:** PENDENTE

**Objetivo:** ingestão de vídeo, amostragem de frames e extração de pose com OpenPose ou equivalente local reproduzível (ex.: YOLO-pose/RTMPose via ONNX, mais leve em GPU), registrando versão/licença do modelo. Fonte primária: sessões simuladas de DAT-04; datasets públicos (UI-PRMD, fall detection) como complemento se acessíveis.

**Aceite:** pipeline processa as amostras de DAT-04/DAT-01/DAT-02; saída de landmarks por frame; limitações de hardware documentadas; testes com vídeo sintético curto.

### VID-02 — Detecção de objetos/eventos com YOLOv8

**Status:** PENDENTE

**Objetivo:** aplicar YOLOv8 para detectar objetos/áreas críticas nos frames e correlacionar com a pose para identificar eventos fora do padrão (ex.: apoio incorreto, ausência de movimento esperado).

**Aceite:** versão e pesos do YOLOv8 registrados com licença; detecções por frame persistidas; regras de desvio explicitamente documentadas como demonstrativas.

### VID-03 — Relatório automático de desvios

**Status:** PENDENTE

**Objetivo:** consolidar pose + detecções em relatório por sessão: timeline de eventos, desvios do padrão, trechos de vídeo/frame de referência e confiança.

**Aceite:** relatório reproduzível a partir dos artefatos; exemplos de desvios reais do conjunto de teste incluídos; linguagem deixa claro que é análise assistiva, não avaliação clínica.

### ANO-01 — Detector de anomalias em séries temporais de sinais vitais

**Status:** PENDENTE

**Objetivo:** implementar detecção de anomalias em batimentos, pressão arterial e oxigenação (métodos estatísticos/ML locais, ex.: Isolation Forest, z-score,change-point), avaliada contra ground truth.

**Aceite:** métricas no teste reservado conforme protocolo DAT-03; parâmetros justificados; saída inclui janela temporal e valores que motivaram o alerta.

### ANO-02 — Detecção de anomalias em evolução de prescrições

**Status:** PENDENTE

**Objetivo:** identificar alterações inesperadas em prescrições ao longo da internação (dose, frequência, medicamento), comparando com padrões do conjunto de treino e regras explícitas.

**Aceite:** casos de teste cobrem: mudança abrupta de dose, medicamento fora do padrão, interrupção; saída referencia o registro anterior/posterior que motivou o alerta.

### ANO-03 — Detecção de anomalias em padrões de movimentação

**Status:** PENDENTE

**Objetivo:** aplicar o detector de ANO-01 (ou método análogo) sobre séries de movimentação extraídas na trilha de vídeo/pose, unificando com o pipeline de alertas.

**Aceite:** séries de movimentação alimentam o mesmo formato de entrada do detector; resultado avaliado no teste reservado; dependência de VID-01 declarada — se vídeo não concluir, usar série sintética de DAT-02 e registrar a limitação.

### INT-01 — Serviço de alertas integrado

**Status:** PENDENTE

**Objetivo:** unificar saídas de AUD-03, VID-03 e ANO-01/02/03 em eventos de alerta padronizados (tipo, severidade demonstrativa, evidências, paciente, timestamp), com persistência local e API.

**Aceite:** endpoint ou serviço lista alertas por paciente; cada alerta carrega evidências rastreáveis; nenhum alerta é rotulado como diagnóstico; testes cobrem isolamento por paciente.

### INT-02 — Fluxo de revisão e auditoria (evolução da Fase 3)

**Status:** PENDENTE

**Objetivo:** adaptar o padrão de revisão persistida da Fase 3 para alertas multimodais: rascunho com snapshot/hash, decisão humana explícita, log correlacionado.

**Aceite:** decisão única por alerta; identidade declarada (não autenticação); auditoria registra alerta, evidências e decisão; testes com base temporária.

### ENT-01 — Relatório técnico e vídeo

**Status:** PENDENTE

**Objetivo:** consolidar relatório técnico (fluxo multimodal, modelos por tipo de dado, resultados e exemplos de anomalias detectadas) e gravar vídeo de até 15 min: upload/processamento, análise de áudio e vídeo, detecção de anomalias, integração Azure e fluxo do alerta à equipe.

**Aceite:** relatório com diagramas e métricas reais dos testes reservados; vídeo publicado no YouTube/Vimeo (link registrado); evidências de execução real, sem simulação apresentada como real.

## Questões em aberto

- Azure: confirmar orçamento e quem provisiona os recursos (NUV-01 é bloqueio humano).
- Vídeo: resolvido em 02/12/2026 — sessões de fisioterapia simuladas gravadas por voluntário (DAT-04, protocolo em `docs/PROTOCOLO_GRAVACAO_VIDEO.md`), com ground truth de correto/desvio. Datasets públicos de reabilitação permanecem complemento opcional.
- Escopo mínimo viável: se o prazo apertar, priorizar ANO-01/02 + INT-01/02 (detecção e alertas) e tratar áudio/vídeo como trilhas paralelas.
