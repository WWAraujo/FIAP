#!/usr/bin/env bash
# Publica o FT-14 GGUF no Hugging Face Hub.
# Uso: HF_TOKEN=hf_... bash fase3/scripts/publish_ft14_hf.sh [repo_id]
# Ex.: HF_TOKEN=hf_... bash fase3/scripts/publish_ft14_hf.sh seu-usuario/ft14-medpt-gguf
set -euo pipefail

FASE3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="$FASE3_DIR/llm/models/ft14"
REPO_ID="${1:-${HF_REPO_ID:-}}"
HF_CLI="$FASE3_DIR/llm/.venv/bin/hf"

[ -n "$REPO_ID" ] || { echo "ERRO: informe o repo_id (ex.: usuario/ft14-medpt-gguf)" >&2; exit 1; }
[ -n "${HF_TOKEN:-}" ] || { echo "ERRO: exporte HF_TOKEN com token de escrita" >&2; exit 1; }
[ -x "$HF_CLI" ] || HF_CLI="$(command -v hf || command -v huggingface-cli)"

cd "$MODELS"
sha256sum -c FT14_MedPT_20261020-Q4_K_M.gguf.sha256

TMP="$(mktemp -d)"
cp HF_MODEL_CARD.md "$TMP/README.md"
cp system_prompt_ft14_medpt.txt "$TMP/"

"$HF_CLI" upload "$REPO_ID" "$TMP/README.md" README.md
"$HF_CLI" upload "$REPO_ID" "$TMP/system_prompt_ft14_medpt.txt" system_prompt_ft14_medpt.txt
"$HF_CLI" upload "$REPO_ID" FT14_MedPT_20261020-Q4_K_M.gguf FT14_MedPT_20261020-Q4_K_M.gguf
"$HF_CLI" upload "$REPO_ID" FT14_MedPT_20261020-Q4_K_M.gguf.sha256 FT14_MedPT_20261020-Q4_K_M.gguf.sha256

rm -rf "$TMP"
echo "Publicado em https://huggingface.co/$REPO_ID"
