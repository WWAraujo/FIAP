# Desenvolvimento e documentação — Fase 4

## Fonte de verdade e escopo

Leia `PROPOSTA.md`, `README.md` e `docs/PLANO_EXECUCAO.md` antes de alterar código. O enunciado contém os requisitos; não é relatório de implementação. Siga a autorização vigente do usuário. Implemente somente o necessário à tarefa. Este projeto é um protótipo acadêmico, sem validação clínica ou autenticação profissional: alertas são sinais para revisão humana, nunca diagnóstico ou prescrição automática.

## Relação com a Fase 3

`fase4/` é um projeto independente. Pode reutilizar contratos e padrões da Fase 3 (`fase3/src/medical_assistant/`), mas não depende dos pesos FT-11 nem dos bancos operacionais dela. Dados de pacientes são próprios e sintéticos; não importar `fase3/data/` operacional.

## Regras de dados e credenciais

- Somente dados sintéticos ou públicos com licença registrada. Nunca dados reais de pacientes, nem áudio/vídeo de consultas reais.
- Credenciais Azure ficam em variáveis de ambiente ou segredos locais, nunca no Git. O desenvolvimento deve funcionar com adaptadores locais/mock sem credenciais; a integração real é validada separadamente (NUV-01).
- Pesos de modelos (OpenPose, YOLOv8 etc.), bancos, logs e resultados operacionais ficam fora do Git. Manifestos registram origem, versão, licença e hash.
- Testes usam mocks de rede/modelo; não reabrir teste reservado já consumido; não normalizar saídas para fabricar aprovação.

## Responsabilidades dos documentos

| Arquivo | Responsabilidade |
|---|---|
| `README.md` | Entrada do projeto: escopo, limitações, comandos. Atualizar ao mudar fluxo ou dependência. |
| `PROPOSTA.md` | Enunciado original, sem marcar requisitos como concluídos. Preservar texto institucional. |
| `docs/PLANO_EXECUCAO.md` | Tarefas, status, ambiente, comandos, resultados e artefatos. Marcar em andamento antes e concluir apenas com evidência. |
| `docs/RELATORIO_TECNICO.md` | Arquitetura efetiva, modelos por tipo de dado, avaliação e limitações. Criar quando houver implementação validada. |
| `docs/GUIA_VALIDACAO.md` | Casos reproduzíveis e procedimento manual. Não declarar testes executados sem registro. |
| `docs/ROTEIRO_VIDEO.md` | Plano do vídeo de até 15 minutos; distinguir roteiro de vídeo gravado. |
| `docs/DADOS_EXTERNOS.md` | Proveniência, licenças, hashes e limitações das fontes externas. Atualizar ao adicionar fonte. |

Ao mudar comportamento, atualize somente os documentos afetados. Não alegar conformidade LGPD, segurança total ou validação clínica com base em mocks ou dados sintéticos.

## Comandos

Ambiente em `fase4/.venv` (Python 3.14.4). Testes, quando existirem:

```bash
fase4/.venv/bin/python -B -m pytest fase4/tests -q -p no:cacheprovider
```
