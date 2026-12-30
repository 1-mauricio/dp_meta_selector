# Protocolo v5.2: replicação externa independente

**Estado:** congelado em 2026-12-05, ANTES de listar, baixar ou avaliar qualquer
candidato novo. Até este momento, nenhuma página da API do Kaggle além da 30
(posições 1–600, examinadas na v5.1) e nenhum dataset do Hugging Face foi
listado para este estudo.

Protocolos anteriores, inalterados:
- `CONFIRMATORY_PROTOCOL_V5_1.md`
  (sha256 66933d771548a8048b38c5952dbc4a9e1675c31694421c0b39d5063af5dfc183)
- `CONFIRMATORY_PROTOCOL_V5_1_AMENDMENT_EXTERNAL.md`
  (sha256 6a9264b5a59527f1be954417f9b7b4572646901e784e6ec3cd7af9fe6086f2d1)

Motivo: a confirmação externa v5.1 (31 famílias: 2 OpenML, 5 UCI e 24 Kaggle)
deu +0,283 p.p., IC95% [−0,026; 0,719] frente a b8u, e o critério não foi
atingido. Esse resultado é conhecido e motiva esta replicação. Ele não entra
no desfecho primário.

## O que não muda
- Seletores congelados: exatamente os modelos de `results/holdout-v5_1/models/`
  (`v5.joblib`, `v4_rf.joblib`, `v5_1.joblib`), com hashes em
  `results/holdout-v5_1/frozen.json`. Sem retreino nem ajuste de τ, fallback,
  features ou portfólio.
- 15 opções, 8 ε, 3 repetições, `tanh`, encoding, split estratificado 75/25,
  semente base 20260918 e auditoria de ledger em todo ajuste.
- Elegibilidade: 200–50.000 instâncias (após remover linhas sem alvo),
  2–30 classes, ≤ 512 atributos codificados, schema válido pelos validadores
  existentes.
- Alvo, limpeza, tabela única e revisão de origem seguem as regras da emenda
  externa v5.1 e do executor `scripts/external_kaggle_stage2_v5_1.py`: alvo
  único com evidência textual literal na descrição da fonte; na falta dela,
  excluir. Sem escolha de variantes nem concatenação de tabelas.

## Desfecho primário e critério
- Ganho médio em BA do seletor sobre `..._b8u`, com peso igual por família e
  média sobre ε e repetições, **somente nas famílias novas da v5.2**.
- Bootstrap percentil por família: 20.000 reamostragens, semente 20261205.
- Sucesso: limite inferior do IC95% > 0.
- Caudas (fração de perdas > 1 p.p. e CVaR90) e secundários (H27, old_NB e os
  demais do protocolo base) com Holm, exatamente como no protocolo base.

## Tamanho da amostra
- Alvo: **80 famílias novas**. Parar ao atingir 80, na ordem sorteada.
- Justificativa: simulação por bootstrap dos ganhos das 31 famílias v5.1
  (dp 1,10 p.p.) dá poder ≈ 0,84 para N = 80 se o efeito verdadeiro for
  0,28 p.p. (0,70 para N = 60). Para um efeito de 0,20 p.p., o poder cai para
  ≈ 0,44. Esta limitação fica registrada antes dos dados.
- Se as fontes se esgotarem antes de 80, analisar o N obtido com o mesmo
  critério e relatar o N e o poder correspondente.
- Sem análise interina e sem parada por resultado. Nenhum ajuste privado
  começa antes de o manifesto final ser salvo com hash.

## Fontes e ordem
1. **Kaggle**, a mesma consulta fixa da v5.1 (`group=public`,
   `sortBy=votes`, `filetype=csv`, `tagids=tabular,classification`; 20 por
   página), **posições 601 a 3.000** (páginas 31 a 150).
   - Se a API devolver menos páginas, usar todas as que devolver e relatar a
     última posição obtida.
   - Os votos mudam com o tempo: todo `ref` presente no catálogo v5.1
     (`results/holdout-v5_1-external/kaggle/catalog.csv`) é excluído antes do
     sorteio, assim como duplicatas por deslocamento de página.
   - Ordem: permutação com semente 20261205 sobre os candidatos restantes.
   - Executor: `scripts/external_kaggle_stage2_v5_2.py`.
2. **Hugging Face Hub**, somente se a etapa 1 render menos de 80 famílias:
   - Consulta fixa: `GET https://huggingface.co/api/datasets` com
     `filter=task_categories:tabular-classification`, `sort=downloads`,
     `direction=-1`, primeiros **1.000** datasets públicos e não restritos
     (sem `gated`), com ao menos um arquivo CSV ou Parquet.
   - Ordem: permutação com semente 20261206.
   - Mesma elegibilidade, regra de alvo (coluna declarada no dataset card) e
     disjunção. O executor desta etapa reutiliza a validação do Kaggle e é
     escrito somente se a etapa 2 for acionada, antes de qualquer listagem.
- Parar ao atingir 80 famílias somando as duas fontes.

## Disjunção
- As mesmas regras da v5.1 (nome normalizado, família canônica e semântica,
  origem declarada, URL/DOI; na dúvida, excluir), aplicadas contra todos os
  manifestos de `data/`, o catálogo OpenML completo, o catálogo UCI, **as 31
  famílias da v5.1 e todos os 600 candidatos Kaggle já examinados**.
- Descrição que declare UCI ou OpenML como origem exclui o candidato.
- Uma família por dataset. Substituição só pela ordem sorteada, em caso de
  falha de validação ou carregamento, sem olhar resultados.

## Análises secundárias declaradas
- Combinação v5.1 + v5.2 (31 + N famílias), apenas descritiva, sem critério de
  sucesso.
- Estratos por fonte (Kaggle e, se houver, Hugging Face), exploratórios.

## Ressalvas registradas antes dos dados
- Os 600 primeiros do Kaggle eram os mais votados. As posições seguintes podem
  ter qualidade, tamanho e taxa de dados sintéticos diferentes. Isso é uma
  mudança de distribuição esperada e faz parte do teste de transferência.
- Schema, domínios e classes são obtidos da própria base pública. Vale para
  benchmark com dados públicos, não para uso com dados sensíveis.
- Protocolo interno, sem pré-registro público. O congelamento é registrado por
  SHA-256 e commit git antes da coleta.
