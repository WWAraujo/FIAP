#!/usr/bin/env bash
# Sobe o site da Fase 3 com o FT-14 GGUF via llama.cpp (build Vulkan),
# usando o runtime integrado com as cadeias LCEL (BM25, seleção, verificação
# de suporte e redação). O FT-11/RAG original (runtime_server.py) permanece
# como caminho de reprodução e exige os pesos do adapter.
# Uso: bash fase3/scripts/run_ft14_gguf.sh   (a partir de qualquer diretório)
# Requer: fase3/.venv e fase3/llm/.venv configurados (ver README.md) e os
# arquivos em fase3/llm/models/ft14/ + fase3/llm/bin/llama.cpp/ (não versionados).
set -euo pipefail

FASE3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="$FASE3_DIR/llm/bin/llama.cpp"
MODEL_DIR="$FASE3_DIR/llm/models/ft14"
MODEL="$MODEL_DIR/FT14_MedPT_20261020-Q4_K_M.gguf"
PROMPT="$MODEL_DIR/system_prompt_ft14_medpt.txt"
PY="$FASE3_DIR/.venv/bin/python"
LLM_PY="$FASE3_DIR/llm/.venv/bin/python"
LLAMA_PORT=8080
RUNTIME_PORT=8002
STREAMLIT_PORT=8501

for f in "$LLAMA_DIR/llama-server" "$MODEL" "$PROMPT" "$PY" "$LLM_PY"; do
  [ -e "$f" ] || { echo "ERRO: arquivo ausente: $f" >&2; exit 1; }
done

pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

echo "==> 1/3 llama-server (FT-14 GGUF) em http://127.0.0.1:$LLAMA_PORT"
"$LLAMA_DIR/llama-server" -m "$MODEL" --port "$LLAMA_PORT" --reasoning off -ngl 99 &
pids+=($!)

for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null 2>&1 && break
  sleep 2
done
curl -sf "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null || { echo "ERRO: llama-server não respondeu" >&2; exit 1; }

echo "==> 2/3 runtime FT-14 com cadeias LCEL em http://127.0.0.1:$RUNTIME_PORT"
(cd "$FASE3_DIR/llm/src/rag" && "$LLM_PY" -B runtime_server_gguf.py --port "$RUNTIME_PORT") &
pids+=($!)

for i in $(seq 1 60); do
  curl -sf "http://127.0.0.1:$RUNTIME_PORT/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -sf "http://127.0.0.1:$RUNTIME_PORT/health" >/dev/null || { echo "ERRO: runtime FT-14 não respondeu" >&2; exit 1; }

echo "==> 3/3 Streamlit em http://localhost:$STREAMLIT_PORT"
(cd "$FASE3_DIR" && FT11_RUNTIME_URL="http://127.0.0.1:$RUNTIME_PORT" "$PY" -B -m streamlit run app.py \
  --server.port "$STREAMLIT_PORT" --server.headless true) &
pids+=($!)

wait
