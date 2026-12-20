# Fase 3 — Assistente médico acadêmico

Protótipo para médicos/equipe assistencial, com prontuários sintéticos, FT-14 GGUF (Qwen3.5-9B com continuação MedPT, quantizado Q4_K_M via llama.cpp), LangChain/LCEL, LangGraph, fontes e revisão registrada. O FT-11 (QLoRA) permanece como seleção histórica em `best_model.json`, pendente de reprodução dos pesos. Não foi validado clinicamente e não tem autenticação profissional. O sistema não emite prescrição ou diagnóstico definitivo.

## Iniciar no PyCharm

Há dois ambientes independentes. Se os SDKs já estão configurados, não os recrie.

| Processo | Interpretador | Configuração |
|---|---|---|
| FT-14/RAG | `fase3/llm/.venv/bin/python` | Script `fase3/llm/src/rag/runtime_server_gguf.py` (porta 8002) + `llama-server` na 8080 |
| Interface | `fase3/.venv/bin/python` | Módulo `streamlit`, parâmetros `run app.py`, diretório de trabalho `fase3` |

O caminho integrado pronto é `bash fase3/scripts/run_ft14_gguf.sh`, que sobe llama-server, o runtime FT-14 e o Streamlit. Manualmente, na raiz FIAP, inicie primeiro o modelo e aguarde a prontidão:

```bash
fase3/llm/bin/llama.cpp/llama-server -m fase3/llm/models/ft14/FT14_MedPT_20261020-Q4_K_M.gguf --port 8080 --reasoning off -ngl 99
fase3/llm/.venv/bin/python -B fase3/llm/src/rag/runtime_server_gguf.py --port 8002
```

Mensagem esperada: `FT-14/GGUF com cadeias LCEL pronto em http://127.0.0.1:8002`. Em outro terminal:

```bash
cd fase3
FT11_RUNTIME_URL=http://127.0.0.1:8002 .venv/bin/python -B -m streamlit run app.py
```

Abra **http://localhost:8501**. Não há botão de inicialização. Selecione um paciente e use Atendimento, Prontuário, Triagem e Auditoria. O processo do modelo mantém uma cópia carregada; o servidor HTTP atende as consultas em sequência.

## Preparar outro ambiente

A instalação validada usa Linux, Python 3.14.4 e GPU AMD RX 9060 XT de 16 GiB com ROCm. `llm/requirements.txt` é específico desse ambiente. Em um clone, prepare cada módulo separadamente:

```bash
cd fase3
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install -e .
cd llm
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

Esses comandos não instalam o driver da GPU. O caminho FT-14 GGUF não exige ROCm: roda via llama.cpp em CPU ou GPU genérica. A base Qwen e os adapters FT-10/FT-11 são arquivos grandes locais e não estão no Git; os pesos do FT-11 estão pendentes de reprodução nesta máquina. O FT-14 GGUF está em `llm/models/ft14/` (não versionado) e pode ser obtido pelo [guia de compartilhamento](docs/COMPARTILHAR_FT14.md) ou Hugging Face. Obtenção e reprodução do FT-11 estão no [README LLM](llm/README.md). Nova execução de treino não herda o recibo do modelo histórico.

`best_model.json`, a configuração do adapter e o manifesto registram a seleção FT-11 com caminhos absolutos da execução original. Quando esses caminhos não existem, o runtime FT-11 procura o adapter em `llm/artifacts/adapters/<run_id>/adapter`, a base em `llm/models/base/Qwen3.5-9B` e o prompt em `llm/data/factual_v2/`; o runtime FT-14/GGUF confere o SHA-256 do GGUF e o prompt em `llm/models/ft14/`. Sem os arquivos locais, o clone não executa inferência. Os testes de software usam mocks e podem ser executados sem carregar os pesos.

## Comportamento disponível

- Prontuário: SQLite relido a cada consulta. Alergias e IMC têm rotas determinísticas com fontes.
- Fatos do paciente: medicamentos, exames, consultas futuras, idade e sinais vitais são recuperados do contexto e conferidos pelo FT-14 na cadeia LCEL factual. A resposta copia registros fornecidos ou declara ausência, sem inferir tratamento.
- Documentos: BM25, seleção documental FT-14, verificação de suporte e fontes com título, versão, trecho e offsets; o modelo também redige a resposta ao médico (`dados.redacao`), com fallback ao trecho literal. O corpus oficial admitido contém páginas de portaria, sem anexos clínicos; não supor cobertura completa dos PCDTs.
- Triagem: grafo LangGraph com estado isolado, consulta ao prontuário/documentos, exames reais pendentes/vencidos, alertas e propostas rastreáveis. Regras de prioridade são demonstrativas. Sem documento pertinente, o sistema solicita completar evidências.
- Revisão: cada rascunho elegível tem snapshot/hash e estado pendente. O usuário informa responsável, decisão e confirmação explícita. A decisão é única e vinculada ao paciente. A identidade é declarada, não autenticação profissional; testes simulados não são aprovação clínica.

O catálogo `tools` contém somente `calcular_imc`. O chat ainda usa regras para reconhecer rotas; não há agente escolhendo tools automaticamente. Não há rota geral de conhecimento livre sem documentos. Bloqueios lexicais e conferência de fontes reduzem erros, mas não garantem segurança universal.

## Banco e registros locais

`data/prontuarios.db` contém os prontuários; `data/reviews.db`, snapshots/decisões. `logs/audit.log` grava respostas completas, consultas, fontes, modelo, workflow e revisão correlacionados. Resultados do runtime ficam em `llm/artifacts/experiments/`. Esses dados não entram no Git.

Um banco vazio recebe um paciente sintético inicial. Para gerar os dez perfis de simulação, no SDK API a partir de `fase3`:

```bash
.venv/bin/python -B -m medical_assistant.clinical.seed_patients
```

O seed conserva registros existentes, incluindo os IDs renomeados conhecidos `paciente_*`; um banco novo usa os IDs sintéticos originais. Não usar dados reais de pacientes. Para outra máquina, transfira a base de demonstração separadamente ou recrie os exemplos.

## API e testes

A API é opcional ao site. Na raiz FIAP:

```bash
fase3/.venv/bin/python -B -m uvicorn medical_assistant.application.api:app --app-dir fase3/src --host 127.0.0.1 --port 8000
fase3/.venv/bin/python -B -m pytest fase3/tests -q -p no:cacheprovider
fase3/llm/.venv/bin/python -B -m pytest fase3/llm/tests -q -p no:cacheprovider
```

Rotas: `/assistant/query`, `/workflows`, `/reviews/{id}` e `/reviews/{id}/decision`. A rota `/query` é o legado Ollama, independente do chat FT-14. Contratos em [application/README.md](src/medical_assistant/application/README.md). `FT11_RUNTIME_URL` aponta o chat para o runtime (padrão localhost:8001 do FT-11; use `http://127.0.0.1:8002` para o FT-14/GGUF); o servidor aceita `--port`. `REVIEW_DB_PATH` permite isolar a persistência de revisão em testes.

## Entrega e documentação

O Git inclui código da aplicação, treino/preparação, testes, corpora sintéticos/curados permitidos, metadados e evidências selecionadas. Pesos, SDKs, banco, logs e sondagens operacionais permanecem locais. Não é necessário versionar milhares de execuções.

- [Proposta original](PROPOSTA.md).
- [Relatório técnico e diagramas](docs/RELATORIO_TECNICO.md).
- [Resumo da entrega para o grupo](docs/RESUMO_ENTREGA_GRUPO.md).
- [Guia de validação](docs/GUIA_VALIDACAO.md).
- [Guia simples para compartilhar o candidato FT-14](docs/COMPARTILHAR_FT14.md).
- [Como executar o projeto e o FT-14](docs/EXECUTAR_PROJETO_E_FT14.md).
- [Plano e evidências de execução](docs/PLANO_EXECUCAO.md).
- [Índice da revisão Markdown](docs/REVISAO_DOCUMENTACAO.md).
- [Instruções de manutenção](AGENTS.md).

Desenvolvimento do fluxo acadêmico implementado e validado no escopo registrado no relatório. Gravação/apresentação do vídeo e validação clínica por profissionais não são substituídas por código nem por decisões simuladas em testes.
