# Dados externos — Fase 4

Fontes, licenças, hashes e limitações dos dados baixados em DAT-01 (30/11/2026). Dados brutos ficam fora do Git; somente amostras pequenas e metadados são versionáveis. Nenhum dado contém informações pessoais publicáveis — ver nota de privacidade da Saarbrücken Voice Database.

## PhysioNet — Fantasia Database

- **URL:** https://physionet.org/content/fantasia/1.0.0/ — DOI 10.13026/C2RG61, versão 1.0.0
- **Licença:** Open Data Commons Attribution License v1.0 (ODC-By 1.0)
- **Citação:** Iyengar N, Peng C-K, Morin R, Goldberger AL, Lipsitz LA. Age-related alterations in the fractal scaling of cardiac interbeat interval dynamics. *Am J Physiol* 1996;271:1078-1084. https://www.ncbi.nlm.nih.gov/pubmed/8898003
- **Conteúdo obtido:** subconjunto `heartbeat.tar.gz` (SHA-256 `ad317067…8cdf`) com 10 séries de intervalo interbatimentos (~2h cada, 5 jovens Y1–Y5 e 5 idosos O1–O5), extraídas em `data/external/fantasia/heartbeat/heartbeat/`.
- **Hashes individuais:** `data/external/fantasia/SHA256SUMS.txt`.
- **Uso:** séries temporais de sinais vitais (FC derivada de RR) para detecção de anomalias. Adultos saudáveis em repouso; anomalias serão geradas com ground truth em DAT-02/DAT-03.

## Saarbrücken Voice Database

- **URL:** https://zenodo.org/records/16874898 — DOI 10.5281/zenodo.16874898, versão v1
- **Licença:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Citação:** Pützer, M., & Barry, W. J. (2008). Saarbruecken Voice Database [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.16874898
- **Conteúdo obtido** (em `data/external/saarbrucken_voice/`):
  - `Dysarthrophonie.zip` — SHA-256 `4aa33dc7…abca`, 137 MB, disartria (múltiplos falantes);
  - `Morbus Parkinson.zip` — SHA-256 `3d6a3bf1…d029`, 5 MB;
  - `Amyotrophe Lateralsklerose.zip` — SHA-256 `27db5358…726a`, 14 MB.
- **Não obtido:** `healthy.zip` (5,7 GB — grupo controle completo). O controle saudável veio do LibriSpeech. Demais arquivos por patologia disponíveis sob demanda no mesmo registro.
- **Formato:** `.nsp` (áudio) e `.egg` (eletroglotografia) por falante; `overview.csv` por grupo com metadados.
- **Privacidade:** `overview.csv` contém IDs de falante, datas de nascimento e diagnósticos — dados pessoais. Permanecem locais/fora do Git; curadoria usa IDs anônimos.
- **Conversão:** `.nsp` requer ferramenta de conversão para WAV (indicada no site stimmdb.coli.uni-saarland.de); tarefa de AUD-01.

## LibriSpeech dev-clean

- **URL:** https://www.openslr.org/resources/12/dev-clean.tar.gz — OpenSLR S12
- **Licença:** CC BY 4.0
- **Citação:** Panayotov V, Chen G, Povey D, Khudanpur S. LibriSpeech: an ASR corpus based on public domain audio books. ICASSP 2015.
- **Conteúdo obtido:** `data/external/librispeech/dev-clean.tar.gz` — SHA-256 `76f87d09…8ab3`, 338 MB, ~5,4h de fala lida por ~40 falantes em FLAC.
- **Uso:** controle de voz saudável para contrastar com a Saarbrücken Voice Database. Apenas amostra de capítulos será extraída; tarball completo permanece local.

## AudioSet (somente metadados)

- **URL:** https://research.google.com/audioset/download.html
- **Licença:** metadados CC BY 4.0; ontologia CC BY-SA 4.0
- **Conteúdo obtido** (em `data/external/audioset/`):
  - `eval_segments.csv` — SHA-256 `f7055f53…d45db`, 20.371 segmentos (YTID, tempos, rótulos);
  - `class_labels_indices.csv` — SHA-256 `cdd10498…8429`, ontologia de 527 classes.
- **Limitação:** AudioSet não distribui áudio — os segmentos apontam para vídeos do YouTube e baixá-los viola os Termos de Serviço do YouTube (confirmado pela equipe Google no grupo audioset-users). Apenas metadados foram obtidos; o áudio real da trilha AUD vem de Saarbrücken Voice Database e LibriSpeech.
