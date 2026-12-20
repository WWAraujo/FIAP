# Executar o projeto e o modelo FT-14

Este guia separa duas coisas que têm requisitos diferentes:

| Objetivo | Modelo | Sistemas | Situação |
|---|---|---|---|
| Testar o FT-14 compartilhado | GGUF Q4_K_M | Windows, macOS e Linux | Disponível pelo llama.cpp. |
| Rodar o site completo da Fase 3 | FT-14 GGUF com RAG | Linux (llama.cpp + SDK LLM) | Caminho atual: `runtime_server_gguf.py` + cadeia v4 (seleção, verificação, redação). |
| Reproduzir o runtime FT-11/RAG original | FT-11 QLoRA | Linux + AMD/ROCm | `runtime_server.py`; **pesos FT-11 pendentes de reprodução** nesta máquina. |
| Usar FT-14 sem RAG | FT-14 GGUF | Windows, macOS e Linux | Ponte `gguf_runtime_server.py` mantida como modo standalone. |

O FT-14 não deve ser colocado no lugar do FT-11 em `best_model.json`: o runtime FT-11 confere hashes e a configuração RAG, e `best_model.json` permanece o registro da seleção histórica. O runtime FT-14/GGUF (`runtime_server_gguf.py`, porta 8002) é iniciado separadamente e mantém o mesmo contrato `/query` usado pelo site; a ponte standalone usa a porta 8001.

## 1. Executar o FT-14 em qualquer sistema

### Requisitos mínimos práticos

- Windows 10/11 64 bits, macOS Intel/Apple Silicon ou Linux 64 bits.
- Pelo menos 16 GB de RAM recomendados.
- Cerca de 7 GB livres para modelo, prompt e binário.
- Os quatro arquivos compartilhados: GGUF, `.sha256`, prompt e README.
- Baixar os arquivos no https://drive.google.com/drive/folders/1WSLm9vIEQDMthPerf1nauMcAyNNgtNbd?usp=sharing

### Passos

1. Baixe os arquivos compartilhados para uma mesma pasta.
2. Confira o arquivo:

   ```bash
   sha256sum -c FT14_MedPT_20261020-Q4_K_M.gguf.sha256
   ```

   No Windows, use `certutil -hashfile FT14_MedPT_20261020-Q4_K_M.gguf SHA256` e compare o resultado com o `.sha256`.

3. Baixe e extraia o binário correspondente ao sistema na [release b12138 do llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12138): `win-cpu-x64`, `macos-arm64`, `macos-x64` ou `ubuntu-x64`.
4. Execute na pasta em que estão o binário, o modelo e o prompt:

   ```bash
   ./llama-cli -m ./FT14_MedPT_20261020-Q4_K_M.gguf \
     --system-prompt-file ./system_prompt_ft14_medpt.txt \
     -p "Responda somente OK." -n 16 --reasoning off --single-turn
   ```

   No Windows, troque `./llama-cli` por `.\llama-cli.exe` e use PowerShell.

O resultado esperado é `OK`. Esse passo executa somente o FT-14; ele não abre o site, RAG, prontuários ou LangGraph.

## 2. Rodar o site com FT-14 GGUF

Além do llama.cpp, precisa de Python 3.14 e do projeto FIAP. Nesta máquina os arquivos já estão no repositório (não versionados):

- modelo GGUF, checksum, prompt e README em `fase3/llm/models/ft14/`;
- binário llama.cpp b12138 (build Vulkan, detecta a RX 9060 XT) em `fase3/llm/bin/llama.cpp/`.

Para conferir a integridade do modelo:

```bash
cd fase3/llm/models/ft14
sha256sum -c FT14_MedPT_20261020-Q4_K_M.gguf.sha256
```

O resultado esperado é `OK`. Para subir site + modelo de uma vez:

```bash
bash fase3/scripts/run_ft14_gguf.sh
```

O script sobe llama-server, o `runtime_server_gguf.py` (cadeia LCEL completa, porta 8002) e o Streamlit já apontado para ele; aguarda a prontidão de cada etapa e encerra os processos juntos (Ctrl+C). Equivalente manual, em três terminais:

```bash
# 1. Modelo (qualquer diretório)
fase3/llm/bin/llama.cpp/llama-server \
  -m fase3/llm/models/ft14/FT14_MedPT_20261020-Q4_K_M.gguf \
  --port 8080 --reasoning off -ngl 99

# 2. Runtime FT-14 com cadeias LCEL, na raiz de fase3/llm/src/rag
cd fase3/llm/src/rag
../../.venv/bin/python -B runtime_server_gguf.py --port 8002

# 3. Site
cd ../../..
FT11_RUNTIME_URL=http://127.0.0.1:8002 .venv/bin/python -B -m streamlit run app.py
```

Abra `http://localhost:8501`. A interface, prontuários, IMC, revisões, workflow e RAG documental com fontes funcionam sobre o FT-14 GGUF. O build Vulkan usa a GPU AMD; sem ele, o llama.cpp cai para CPU (~7 t/s de geração nesta máquina, ~40 t/s via Vulkan). Para o modo standalone sem RAG, use a ponte `medical_assistant.retrieval.gguf_runtime_server` (porta 8001) conforme a versão anterior deste guia — ela não executa a cadeia documental nem devolve fontes de protocolo.

### 2.1 FT-14 dentro das cadeias LCEL (com RAG e redação)

O runtime `fase3/llm/src/rag/runtime_server_gguf.py` executa a mesma cadeia da v4 — BM25 → seleção JSON restrita → conferência de suporte → **redação da resposta ao médico** (`dados.redacao`, com `dados.trecho` preservado) — usando o FT-14 GGUF via llama.cpp. Requer o SDK LLM (`fase3/llm/.venv`) e o llama-server na porta 8080:

```bash
# 1. Modelo (como acima)
fase3/llm/bin/llama.cpp/llama-server \
  -m fase3/llm/models/ft14/FT14_MedPT_20261020-Q4_K_M.gguf \
  --port 8080 --reasoning off -ngl 99

# 2. Runtime FT-14 com cadeias, na raiz de fase3/llm/src
cd fase3/llm/src
../../.venv/bin/python -B -m rag.runtime_server_gguf --port 8002

# 3. Aplicação apontando para o runtime GGUF
cd ../../..
FT11_RUNTIME_URL=http://127.0.0.1:8002 fase3/.venv/bin/python -B -m streamlit run app.py
```

Diferenças do FT-11: o FT-14 é mesclado/quantizado, não há "base sem adapter" para a conferência de suporte (usa o próprio FT-14) e as métricas do piloto FT-11 não se transferem. Execuções ficam em `llm/artifacts/experiments/*_gguf01_*/`.

## 3. Reproduzir o runtime FT-11/RAG original

Este é o caminho histórico do modelo selecionado, não o padrão atual — o site completo hoje roda com o FT-14 GGUF (seção 2.1). Para reproduzir o FT-11, o colega precisa de:

- Linux, Python 3.14.4, GPU AMD com ROCm e 16 GB de VRAM na configuração validada;
- uma cópia do repositório;
- a base `Qwen/Qwen3.5-9B` com aproximadamente 19 GB;
- o adapter FT-11 com seu `manifest.json`, em `llm/artifacts/adapters/20261005T120430Z_qwen3.5_9b_qlora_rocm/`.

Depois de instalar os dois ambientes descritos no [README principal](../README.md), inicie em terminais separados, na raiz FIAP:

```bash
fase3/llm/.venv/bin/python -B fase3/llm/src/rag/runtime_server.py
```

Espere a mensagem `FT-11/RAG pronto`. Em outro terminal:

```bash
cd fase3
.venv/bin/python -B -m streamlit run app.py
```

Abra `http://localhost:8501`.

## 4. Limitação FT-14

A ponte standalone aceita GGUF/llama.cpp sem RAG documental. O runtime integrado `runtime_server_gguf.py` executa a cadeia v4 completa com o FT-14 (seleção, verificação e redação) e é o modelo executável da aplicação nesta máquina. O FT-14 continua candidato experimental: não altera a seleção registrada em `best_model.json` (FT-11, pesos pendentes de reprodução) e exige avaliação própria para novas afirmações de qualidade.

Use o [guia de compartilhamento](COMPARTILHAR_FT14.md) para distribuição do modelo e o [README](../README.md) para a aplicação integrada.
