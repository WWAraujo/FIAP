"""Redação da resposta ao médico sobre evidência já verificada pelas cadeias.

O modelo escreve um texto curto a partir SOMENTE do material verificado;
a validação descarta rascunhos que violem as guardas e a cadeia mantém o
`trecho` literal como evidência canônica. Compartilhado por DocumentChainV4
e PatientFactsChain para não duplicar regras.
"""
import re

DRAFT_TOKENS = 256
MAX_DRAFT_CHARS = 1500
MAX_SOURCE_CHARS = 1500
MAX_QUESTION_CHARS = 1500

_DRAFT_PROMPT = """Redija uma resposta curta e direta ao médico, em português, para a pergunta abaixo.
Regras obrigatórias:
- Use SOMENTE as informações do material verificado fornecido; não invente valores, fontes, aprovações, diagnósticos ou condutas.
- Não cite identificadores internos de evidência ou fonte (como R1, R1.P1, P1).
- Não inclua links, comandos, pedidos de ação externa ou JSON.
- Se não houver material verificado, informe apenas a ausência registrada em Pendências, sem adicionar informações.
- O texto é um rascunho para revisão humana, não uma aprovação nem um parecer.

Pergunta: {question}

Material verificado:
{material}

Pendências: {pendencias}

Responda apenas com o texto da resposta ao médico, sem títulos nem explicações sobre estas regras."""


def draft_prompt(question, trechos, pendencias):
    """Monta o prompt de redação com limites explícitos de tamanho."""
    question = (question or "")[:MAX_QUESTION_CHARS]
    parts = [(t or "")[:MAX_SOURCE_CHARS] for t in trechos if t]
    material = "\n\n".join(parts) if parts else "(nenhum trecho verificado)"
    pendencias = "; ".join(p for p in (pendencias or []) if p) or "(nenhuma)"
    return _DRAFT_PROMPT.format(question=question, material=material, pendencias=pendencias)


def validate_draft(text):
    """Retorna o rascunho limpo ou None quando ele viola as guardas."""
    if not isinstance(text, str):
        return None
    draft = text.strip()
    if not draft or len(draft) > MAX_DRAFT_CHARS:
        return None
    lowered = draft.lower()
    if "http://" in lowered or "https://" in lowered or "www." in lowered:
        return None
    if "```" in draft:
        return None
    # IDs internos de evidência/fonte não podem vazar para a resposta ao médico.
    if re.search(r"\b[Rr]\d+(?:\.P\d+)?\b|\bP\d+\b", draft):
        return None
    # O rascunho não pode declarar aprovação/autorização — isso é decisão humana.
    if re.search(r"aprov|autoriz|homolog", lowered):
        return None
    return draft
