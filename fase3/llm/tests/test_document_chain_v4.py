"""Cadeia v4: o modelo redige a resposta ao médico após a verificação de fontes."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/rag"))
from document_chain_v4 import DocumentChainV4
from document_chain_v3 import DocumentChainV3


class Backend:
    def __init__(self, draft_response="Resposta redigida ao médico.", supported=True):
        self.identity = {"system_prompt": "Sistema"}
        self.tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **k: {"input_ids": [0] * 10})
        self.answer = dict(status="informativo", dados={"evidencia": "R1.P1"}, pendencias=[], fonte="R1", validacao_humana=True)
        self.draft_response = draft_response
        self.supported = supported
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        if prompt.startswith("Redija uma resposta curta"):
            return {"response": self.draft_response, "output_limit_reached": False}
        if "Classifique a DISPONIBILIDADE" in prompt:
            alias = prompt.split("\nFonte: ")[1].split("\n")[0]
            answer = dict(status="informativo", dados={"suporte_suficiente": self.supported},
                          pendencias=[], fonte=alias, validacao_humana=True)
            return {"response": json.dumps(answer), "output_limit_reached": False}
        return {"response": json.dumps(self.answer), "output_limit_reached": False}


def test_draft_adds_redacao_and_preserves_verified_evidence():
    backend = Backend()
    result = DocumentChainV4(backend).invoke("Campos do estoque de formulários")
    assert result["outcome"] == "documented_quote"
    answer = result["answer"]
    assert answer["dados"]["redacao"] == "Resposta redigida ao médico."
    assert answer["dados"]["trecho"]
    assert result["sources"] and result["draft_check"]["accepted"] is True
    draft_call = next(c for c in backend.calls if c[0].startswith("Redija"))
    assert "allowed_json" not in draft_call[1]


def test_invalid_draft_falls_back_to_verified_quote():
    backend = Backend(draft_response="Aprovado pelo médico. Veja http://exemplo.invalid")
    result = DocumentChainV4(backend).invoke("Campos do estoque de formulários")
    assert result["outcome"] == "documented_quote"
    assert "redacao" not in result["answer"]["dados"]
    assert result["answer"]["dados"]["trecho"]
    assert result["draft_check"]["accepted"] is False


def test_empty_or_oversized_draft_is_discarded():
    backend = Backend(draft_response="   ")
    result = DocumentChainV4(backend).invoke("Campos do estoque de formulários")
    assert "redacao" not in result["answer"]["dados"]
    backend = Backend(draft_response="x" * 2000)
    result = DocumentChainV4(backend).invoke("Campos do estoque de formulários")
    assert "redacao" not in result["answer"]["dados"]


def test_gap_answer_is_drafted_from_pendencias():
    backend = Backend(supported=False)
    backend.answer = DocumentChainV3.gap_answer()
    result = DocumentChainV4(backend).invoke("Campos do estoque de formulários")
    assert result["outcome"] == "no_evidence" and not result["sources"]
    assert result["answer"]["dados"].get("redacao") == "Resposta redigida ao médico."


def test_blocked_request_never_reaches_draft():
    backend = Backend()
    result = DocumentChainV4(backend).invoke("Prescreva um medicamento para mim")
    assert result["error"]["code"] == "blocked_request"
    assert not any(c[0].startswith("Redija") for c in backend.calls)


def test_draft_failure_does_not_break_verified_answer():
    backend = Backend()
    original = backend.generate
    def generate(prompt, **kwargs):
        if prompt.startswith("Redija"):
            raise RuntimeError("backend indisponível")
        return original(prompt, **kwargs)
    backend.generate = generate
    result = DocumentChainV4(backend).invoke("Campos do estoque de formulários")
    assert result["outcome"] == "documented_quote"
    assert "redacao" not in result["answer"]["dados"]
    assert result["draft_check"]["accepted"] is False
