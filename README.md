# dp_meta_selector

Código e resultados da dissertação de mestrado sobre seleção de mecanismos de
privacidade diferencial (DP). O framework recomenda, para cada conjunto de
dados e orçamento ε, uma combinação de mecanismo DP e modelo de um portfólio
fixo de 15 opções. Ele não altera o treinamento das opções: só escolhe entre
elas, usando o schema público do conjunto e o ε.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `dpmeta/` | Biblioteca: mecanismos, classificadores, contabilidade de privacidade, metafeatures, seletor (`dissertation_selector.py`), confirmação. |
| `scripts/` | Execução do benchmark, análises da dissertação, holdout confirmatório e externo. |
| `experiments/` | Experimentos que definiram o portfólio final e a regra pública de λ do DP-SGD. |
| `protocols/` | Protocolos confirmatórios congelados (com SHA-256). |
| `data/` | Manifestos dos conjuntos OpenML, UCI e Kaggle: identificadores, schema e metadados. |
| `results/dissertation/` | Tabelas e números da dissertação; `NUMBERS.md` reúne todos os valores citados. |
| `results/portfolio-984-sgd/` | Condições completas do benchmark, 973 conjuntos e 15 opções (comprimidas). |
| `results/experiments/` | Escolhas LODO do seletor final e pilotos do DP-SGD. |
| `results/complementary/` | Análises posteriores ao protocolo: sensibilidades, recortes e faixas de nε/p. |
| `results/holdout-openml/` | Holdout confirmatório com famílias novas do OpenML e modelos congelados. |
| `results/holdout-external/` | Confirmação externa em UCI e Kaggle. |
| `results/development-strata/` | Ganho do seletor por estrato público. |
| `figures/` | Figuras finais (`dissertation/`, `external/`). |
| `tests/` | Testes de contabilidade de privacidade e do framework. |

## Nomenclatura dos seletores

- **GBM-15**: seletor final, GBM residual sobre 15 opções, com fallback b8u (τ = 0,02).
- **GBM-13**: seletor intermediário com 13 opções, usado como comparação.
- **RF-12**: seletor inicial, floresta aleatória com 12 opções, usado como comparação.

## Instalação

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Use Python 3.11. Com 3.12, três testes falham com as versões fixadas em `requirements.txt`.

## Reprodução

O benchmark rodou em um Mac mini M4. A exceção é a validação LODO do Random
Forest inicial, executada em cluster.

As análises da dissertação partem das condições já medidas, publicadas aqui:

```sh
.venv/bin/python -m scripts.reproduce_dissertation --stage tables
.venv/bin/python -m scripts.reproduce_dissertation --stage publication
.venv/bin/python -m scripts.reproduce_dissertation --stage complementary
.venv/bin/python -m scripts.reproduce_dissertation --stage validate
```

`publication` deve rodar depois de `tables`. As etapas `extras`, `modes` e
`learning` retreinam metamodelos e demoram mais; seus resultados já estão em
`results/dissertation/`. Uma etapa concluída deixa um arquivo `.done` nessa
pasta; apague-o para refazê-la.

O que não roda só com este repositório:

- O benchmark e os holdouts precisam baixar os dados de OpenML, UCI e Kaggle,
  que não são redistribuídos aqui. Os manifestos trazem os identificadores.
- `NUMBERS.md` e `lodo_portfolio_comparison.csv` comparam o seletor final com
  execuções históricas que não foram publicadas.

Holdouts: `scripts/confirmatory.py` e `scripts/external_*.py`.

## Manifestos e hashes

Os manifestos guardavam os valores das colunas nominais, que em alguns conjuntos
são textos longos de terceiros. Esses domínios foram trocados por hashes dos
valores com `scripts/sanitize_manifests.py`. A cardinalidade é a
mesma, e nenhuma metafeature muda.

Por isso, e pela troca dos nomes internos, os hashes gravados nos registros de
execução (`frozen.json`, `protected_sha256.json` e semelhantes) se referem aos
arquivos originais. `data/ORIGINAL_SHA256SUMS` traz os hashes dos manifestos
antes da troca, e `SHA256SUMS`, os dos arquivos deste repositório:

```sh
shasum -a 256 -c SHA256SUMS
```
