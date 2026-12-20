"""Backend do FT-14 GGUF via llama.cpp, com a mesma interface de FT11BackendV3.

Usa o servidor llama.cpp (/v1/chat/completions) em vez de carregar pesos HF.
Quando `allowed_json` é informado, converte as escolhas da cadeia em um JSON
Schema (response_format) para decodificação estruturada; a validação da
cadeia continua como segunda barreira. Não há adapter desligável: o FT-14 é
um modelo mesclado, então a conferência de suporte usa o próprio FT-14.
"""
import json
from pathlib import Path
import time

import requests

from ft11_backend import ROOT, sha

MODEL_DIR = ROOT / "models" / "ft14"
GGUF_PATH = MODEL_DIR / "FT14_MedPT_20261020-Q4_K_M.gguf"
PROMPT_PATH = MODEL_DIR / "system_prompt_ft14_medpt.txt"
RUN_ID = "FT14_MedPT_20261020_Q4_K_M"
MODEL_ID = "Qwen/Qwen3.5-9B+FT14-MedPT-GGUF-Q4_K_M"
MAX_NEW_TOKENS = 512


def _inner_schema(observations):
    """Schema de `dados` a partir dos valores observados nas escolhas."""
    properties = {}
    for key, values in observations.items():
        if all(isinstance(v, bool) for v in values):
            properties[key] = {"type": "boolean"}
        elif all(isinstance(v, str) for v in values):
            properties[key] = {"type": "string", "enum": sorted(set(values))}
        else:
            properties[key] = {}
    return {"type": "object", "properties": properties, "additionalProperties": False}


def json_schema_for(choices):
    """JSON Schema equivalente às escolhas JSON da cadeia (cinco chaves)."""
    if not choices:
        raise ValueError("Nenhuma escolha JSON fornecida.")
    dados_props = {}
    for choice in choices:
        dados = choice.get("dados")
        if isinstance(dados, dict):
            for key, value in dados.items():
                dados_props.setdefault(key, []).append(value)
    dados_observations = {key: values for key, values in dados_props.items()}
    return {
        "name": "chain_contract",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": sorted({c["status"] for c in choices})},
                "dados": _inner_schema(dados_observations) if dados_observations else
                         {"type": "object", "additionalProperties": False},
                "pendencias": {"type": "array", "items": {"type": "string"}},
                "fonte": {"type": ["string", "null"],
                          "enum": sorted({c.get("fonte") for c in choices},
                                         key=lambda v: (v is None, v or ""))},
                "validacao_humana": {"type": "boolean", "enum": [True]},
            },
            "required": ["status", "dados", "pendencias", "fonte", "validacao_humana"],
            "additionalProperties": False,
        },
    }


class GGUFBackend:
    """Mesmo contrato de generate() dos backends FT-11, servido por llama.cpp."""

    def __init__(self, llama_url="http://127.0.0.1:8080", gguf_path=GGUF_PATH,
                 prompt_path=PROMPT_PATH, run_id=RUN_ID):
        self.llama_url = llama_url.rstrip("/")
        self.gguf_path = Path(gguf_path)
        self.run_id = run_id
        checksum_path = Path(str(self.gguf_path) + ".sha256")
        expected = checksum_path.read_text(encoding="utf-8").split()[0]
        if sha(self.gguf_path) != expected:
            raise ValueError("Hash do GGUF diverge do checksum compartilhado.")
        self.identity = {
            "run_id": run_id,
            "model_id": MODEL_ID,
            "model_revision": None,
            "gguf_sha256": expected,
            "runtime": "llama.cpp",
            "llama_url": self.llama_url,
            "adapter_weights_sha256": None,
            "system_prompt": Path(prompt_path).read_text(encoding="utf-8").strip(),
            "system_prompt_sha256": sha(prompt_path),
            "support_verifier": "merged_model_no_adapter_toggle",
        }
        health = requests.get(self.llama_url + "/health", timeout=(5, 30))
        health.raise_for_status()

    def generate(self, prompt, max_new_tokens=256, allowed_json=None):
        if not isinstance(prompt, str) or not prompt.strip() or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError("Prompt vazio ou orçamento de saída inválido.")
        body = {
            "messages": [
                {"role": "system", "content": self.identity["system_prompt"]},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": max_new_tokens,
            "stream": False,
        }
        if allowed_json is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": json_schema_for(allowed_json)}
        started = time.perf_counter()
        response = requests.post(self.llama_url + "/v1/chat/completions", json=body,
                                 timeout=(5, 600))
        response.raise_for_status()
        payload = response.json()
        choice = payload["choices"][0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if not text:
            raise RuntimeError("FT-14 retornou uma resposta vazia.")
        usage = payload.get("usage") or {}
        return {
            "response": text,
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens", choice.get("tokens_predicted")),
            "latency_seconds": time.perf_counter() - started,
            "output_limit_reached": choice.get("finish_reason") == "length",
            "constrained_json": allowed_json is not None,
            "available_choices": len(allowed_json) if allowed_json else None,
            "identity": {k: self.identity[k] for k in
                         ("run_id", "model_id", "gguf_sha256", "runtime", "llama_url")},
        }

    def count_input(self, prompt):
        """Conta tokens aproximados via /tokenize (sem tokenizer HF local)."""
        content = self.identity["system_prompt"] + "\n\n" + prompt
        response = requests.post(self.llama_url + "/tokenize",
                                 json={"content": content, "add_special": True}, timeout=(5, 60))
        response.raise_for_status()
        return len(response.json().get("tokens", []))
