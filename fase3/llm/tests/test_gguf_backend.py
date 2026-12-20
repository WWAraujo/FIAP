"""Backend GGUF: contrato de geração, schema das escolhas e identidade."""
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/rag"))
import gguf_backend
from gguf_backend import GGUFBackend, json_schema_for


def make_backend(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"fake-gguf")
    digest = hashlib.sha256(b"fake-gguf").hexdigest()
    Path(str(gguf) + ".sha256").write_text(f"{digest}  model.gguf\n")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("prompt do sistema")
    with patch.object(gguf_backend.requests, "get") as get:
        get.return_value.raise_for_status = lambda: None
        return GGUFBackend(llama_url="http://llama.test", gguf_path=gguf, prompt_path=prompt)


def choices():
    return [
        {"status": "pendente", "dados": {}, "pendencias": ["ausência"], "fonte": None, "validacao_humana": True},
        {"status": "informativo", "dados": {"evidencia": "R1.P1"}, "pendencias": [], "fonte": "R1", "validacao_humana": True},
        {"status": "informativo", "dados": {"evidencia": "R1.P2"}, "pendencias": [], "fonte": "R1", "validacao_humana": True},
    ]


def test_schema_enforces_five_keys_and_provided_ids():
    schema = json_schema_for(choices())["schema"]
    assert schema["required"] == ["status", "dados", "pendencias", "fonte", "validacao_humana"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["status"]["enum"] == ["informativo", "pendente"]
    assert schema["properties"]["fonte"]["enum"] == ["R1", None]
    assert schema["properties"]["dados"]["properties"]["evidencia"]["enum"] == ["R1.P1", "R1.P2"]
    assert schema["properties"]["validacao_humana"]["enum"] == [True]


def test_schema_support_check_uses_boolean():
    support = [dict(status="informativo", dados={"suporte_suficiente": v}, pendencias=[], fonte="R1", validacao_humana=True)
               for v in (True, False)]
    dados = json_schema_for(support)["schema"]["properties"]["dados"]
    assert dados["properties"]["suporte_suficiente"] == {"type": "boolean"}


def test_generate_posts_chat_completion_and_parses(tmp_path):
    backend = make_backend(tmp_path)
    payload = {"choices": [{"message": {"content": "  {\"status\":\"pendente\"}  "}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
    with patch.object(gguf_backend.requests, "post") as post:
        post.return_value.json.return_value = payload
        post.return_value.raise_for_status = lambda: None
        result = backend.generate("pergunta", max_new_tokens=64, allowed_json=choices())
    body = post.call_args.kwargs["json"] if "json" in post.call_args.kwargs else post.call_args[1]["json"]
    assert body["temperature"] == 0 and body["max_tokens"] == 64 and body["stream"] is False
    assert body["response_format"]["type"] == "json_schema"
    assert body["messages"][0]["content"] == "prompt do sistema"
    assert result["response"] == '{"status":"pendente"}'
    assert result["input_tokens"] == 11 and result["output_tokens"] == 3
    assert result["output_limit_reached"] is False and result["constrained_json"] is True
    assert result["identity"]["run_id"] == backend.run_id


def test_generate_without_schema_and_length_finish(tmp_path):
    backend = make_backend(tmp_path)
    payload = {"choices": [{"message": {"content": "texto"}, "finish_reason": "length"}], "usage": {}}
    with patch.object(gguf_backend.requests, "post") as post:
        post.return_value.json.return_value = payload
        post.return_value.raise_for_status = lambda: None
        result = backend.generate("pergunta")
    assert "response_format" not in post.call_args.kwargs["json"]
    assert result["output_limit_reached"] is True and result["constrained_json"] is False


def test_rejects_empty_prompt_and_bad_budget(tmp_path):
    backend = make_backend(tmp_path)
    with pytest.raises(ValueError):
        backend.generate("   ")
    with pytest.raises(ValueError):
        backend.generate("ok", max_new_tokens=0)


def test_tampered_gguf_fails_checksum(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"fake")
    Path(str(gguf) + ".sha256").write_text("0" * 64 + "  model.gguf\n")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("p")
    with pytest.raises(ValueError, match="Hash do GGUF"):
        GGUFBackend(llama_url="http://x", gguf_path=gguf, prompt_path=prompt)
