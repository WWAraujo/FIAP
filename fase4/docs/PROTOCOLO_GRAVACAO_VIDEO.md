# Protocolo de gravação — vídeo de paciente simulado (Fase 4)

Objetivo: obter vídeos curtos de "sessões de fisioterapia" simuladas, com padrão de movimento correto e desvios propositalmente executados, servindo de ground truth para a trilha de vídeo (VID-01/02/03) e de exemplo prático para o vídeo de entrega.

## Consentimento

- A pessoa filmada deve ser avisada de que o vídeo será usado em projeto acadêmico e concordar com a gravação. Guardar registro simples da autorização (mensagem/texto).
- Não filmar rosto identificável é preferível, mas não obrigatório; se houver rosto, o vídeo permanece local e fora do Git.

## Equipamento e cenário

- Celular em posição fixa (tripé ou apoiado), altura na altura dos joelhos ou quadril, enquadrando corpo inteiro.
- Fundo liso, luz frontal uniforme, sem reflexos. Chão escuro ajuda o contraste.
- Roupa justa e lisa (sem estampa), sem acessórios que confundam a detecção de pose.
- Gravar em paisagem (horizontal), 1080p ou mais, 30 fps.

## Sessões a gravar

Gravar **5 séries** por movimento, ~10–15 s cada, com pausa de 3 s entre elas. Em cada série, anunciar em voz alta (ou na claquete): `correto` ou `desvio-<tipo>`.

| Movimento | Série correta | Desvios a executar |
|---|---|---|
| Agachamento (sentar/levantar de cadeira) | coluna neutra, joelhos alinhados à ponta do pé, desce controlado | joelhos colapsando para dentro; tronco inclinado excessivo; uso de impulso/queda rápida |
| Elevação de panturrilha (em pé, apoio na parede) | amplitude completa, controle na descida | amplitude parcial (meio caminho); balanço com impulso |
| Marcha estacionária ou caminhada curta | passos alternados simétricos | assimetria proposital (uma perna arrastada); lentidão excessiva |
| Elevação de braço (ombro) | amplitude completa, sem compensação | compensação de tronco; amplitude reduzida |
| Repouso (sentado/parado) | estático | pequenos movimentos involuntários contínuos (agitação) — opcional |

Repetir o conjunto **duas vezes** em dias/ângulos ligeiramente diferentes se possível.

## Convenções de nomeação

```text
sessao_<data>_<movimento>_<correto|desvio->_<NN>.mp4
ex.: 2026-12-05_agachamento_desvio-joelho-interno_01.mp4
```

## Entrega

- Copiar os vídeos para `fase4/data/external/simulated_video/raw/` (diretório local, fora do Git).
- Preencher `fase4/data/external/simulated_video/manifest.json` com: data, pessoa (iniciais ou ID anônimo), movimentos gravados, desvios executados, observações.
- Avisar quais séries podem ser consideradas "padrão" e quais "desvio" — isso é o ground truth.

## Notas

- Não é necessário executar todos os desvios; priorizar agachamento e marcha (mais fáceis de detectar por pose).
- Um mesmo vídeo pode conter várias séries — separar ou marcar timestamps no manifesto.
- Qualquer dúvida de execução, consultar o plano em `fase4/docs/PLANO_EXECUCAO.md` (trilha VID).
