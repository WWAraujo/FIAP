"""Cadeia documental v4: seleção/verificação congeladas da v3 + redação pelo modelo.

Adiciona dois passos LCEL após `validate`: o modelo redige a resposta ao médico
usando somente o material já verificado, e `check_draft` aplica guardas. O
`trecho` literal verificado permanece como evidência canônica; `dados.redacao`
é aditiva e pode ser descartada sem piorar a resposta. Não altera os módulos
congelados da v3 — estende DocumentChainV3 e remonta a cadeia.
"""

from langchain_core.runnables import RunnableLambda

from document_chain_v3 import DocumentChainV3
from draft_response import DRAFT_TOKENS, draft_prompt, validate_draft


class DocumentChainV4(DocumentChainV3):
    def __init__(self, backend, **kwargs):
        super().__init__(backend, **kwargs)
        self.chain = (RunnableLambda(self.prepare, name="retrieve_and_budget") |
                      RunnableLambda(self.generate, name="model_select_evidence") |
                      RunnableLambda(self.validate, name="validate_and_resolve_source") |
                      RunnableLambda(self.draft, name="draft_doctor_response") |
                      RunnableLambda(self.check_draft, name="validate_draft"))

    def count_input(self, prompt):
        counter = getattr(self.backend, "count_input", None)
        return counter(prompt) if counter else super().count_input(prompt)

    def draft(self, state):
        answer = state.get("answer")
        if "error" in state or not answer:
            return state
        trechos = [s.get("quoted_text", "") for s in state.get("sources", [])]
        prompt = draft_prompt(state["question"], trechos, answer.get("pendencias"))
        try:
            state["draft_generation"] = self.backend.generate(prompt, max_new_tokens=DRAFT_TOKENS)
        except (RuntimeError, ValueError) as error:
            state["draft_check"] = {"accepted": False, "reason": f"generation_error: {error}"}
        return state

    def check_draft(self, state):
        answer = state.get("answer")
        generation = state.get("draft_generation")
        if not answer or not generation:
            return state
        if generation.get("output_limit_reached"):
            state["draft_check"] = {"accepted": False, "reason": "output_limit_reached"}
            return state
        draft = validate_draft(generation["response"])
        if draft is None:
            state["draft_check"] = {"accepted": False, "reason": "invalid_draft"}
            return state
        answer.setdefault("dados", {})["redacao"] = draft
        state["draft_check"] = {"accepted": True, "chars": len(draft)}
        return state
