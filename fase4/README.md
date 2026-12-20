# Fase 4 — Assistente médico multimodal

Protótipo acadêmico para monitoramento contínuo de pacientes com dados multimodais (áudio, vídeo e sinais vitais), gerando alertas para a equipe médica. Evolui o assistente da Fase 3, mas é um projeto independente em `fase4/` e não depende dos pesos FT-11 (que não têm distribuição pública). Sem validação clínica e sem autenticação profissional: alertas são rascunhos que exigem revisão humana, nunca diagnóstico automático.

## Estado atual

Fase inicial: documentação, plano de execução e ambiente base configurado. Nenhuma implementação ou validação de trilhas foi executada ainda.

## Ambiente

Validado em 30/11/2026 no host Linux:

- Python 3.14.4 (`.venv/` na raiz de `fase4/`, criado com `python3.14 -m venv --without-pip` + bootstrap de pip, pois `ensurepip` não está instalado no sistema);
- Dependências base: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, pytest 9.2.0;
- Dependências de áudio, vídeo e Azure serão adicionadas nas tarefas correspondentes (AUD-01, VID-01, NUV-01/AUD-02), quando os modelos forem escolhidos;
- Dispositivos AMD presentes: `/dev/kfd` e `/dev/dri/renderD128` com ACL de leitura/escrita para o usuário (RX 9060 XT, conforme Fase 3); `rocminfo`/`nvidia-smi` não estão instalados nesta sessão e PyTorch/ROCm ainda não foi configurado em `fase4/.venv` — revalidar acelerador na tarefa que precisar de GPU (ex.: VID-01).

## Instalação

```bash
cd fase4
python3.14 -m venv --without-pip .venv
.venv/bin/python /tmp/get-pip.py   # ou: apt install python3.14-venv (requer sudo)
.venv/bin/python -m pip install -r requirements-dev.txt
```

## Execução

Ainda não há código executável. Consulte [docs/PLANO_EXECUCAO.md](docs/PLANO_EXECUCAO.md) para as tarefas pendentes e o estado vigente.

## Estrutura prevista

```text
fase4/
├── PROPOSTA.md              # Enunciado original do Tech Challenge
├── README.md                # Este arquivo
├── AGENTS.md                # Instruções de desenvolvimento da fase
├── docs/
│   └── PLANO_EXECUCAO.md    # Tarefas, dependências, critérios de aceite e evidências
├── data/                    # Dados sintéticos e amostras curadas (planejado)
├── src/                     # Pacotes da aplicação (planejado)
└── tests/                   # Testes (planejado)
```

## Executar a Fase 3 localmente

O assistente médico da Fase 3 roda nesta máquina com o modelo FT-14 GGUF via llama.cpp (build Vulkan na RX 9060 XT). Modelo e binário ficam em `fase3/llm/models/ft14/` e `fase3/llm/bin/llama.cpp/` (arquivos grandes, fora do Git). Para subir site + modelo:

```bash
bash fase3/scripts/run_ft14_gguf.sh
```

Abra http://localhost:8501. É o FT-14 sem a cadeia RAG documental do FT-11 — ver [guia de execução da Fase 3](../fase3/docs/EXECUTAR_PROJETO_E_FT14.md) para detalhes, limitações e o modo completo FT-11/RAG.

## Documentação

- [Proposta original](PROPOSTA.md)
- [Plano de execução](docs/PLANO_EXECUCAO.md)
- [Instruções de manutenção](AGENTS.md)

Desenvolvimento do protótipo acadêmico. Dados reais de pacientes são proibidos; usar apenas dados sintéticos ou públicos com licença compatível.
