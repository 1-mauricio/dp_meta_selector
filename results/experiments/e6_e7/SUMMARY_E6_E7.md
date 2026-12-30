# E6 e E7 — regularização pública e gap de otimização

Concluídos **55/55 datasets** (40 originais + 15 grandes), com as duas grades completas, em **30.52 minutos** incluindo preparação, piloto, execução, análise e verificação final. Sem redução de grade. E6 contém 4,125 ajustes privados; E7 contém 11,880 registros privados e 3,960 condições sem ruído, estas explicitamente **não DP**. Ajustes com λ idêntico entre políticas são reutilizados dentro do dataset; contagens são de condições registradas, não de computações distintas.

E6 LODO: Δ BA global **+1.83 [+0.66; +3.21] pp**; 4/55 datasets pioram mais de 1 pp (média dos cinco ε e três repetições). Melhor configuração observada em E7: **rule_lodo, 100 passos, clip=2**, Δ **+1.23 [+0.13; +2.54] pp** versus H27 atual. A seleção de configuração em E7 é exploratória.

## Amostra e execução

Base imutável: `results/exp_v5/effective_sample_E1_E4_E5.csv`. Extras: manifesto `data/openml_manifest_984_completed.csv`, 5000<n≤50000, família preenchida, excluídas as famílias dos 40 originais. Embaralhamento com semente 20261111, primeiro representante por família, 6 famílias `all_nominal` e 9 `has_numeric` (inclui mistos). O alias público `king rook vs king`→`kropt` foi unificado, retendo o primeiro representante na ordem sorteada (ID 184) e substituindo ID 46173 pelo próximo numérico (ID 46468). Os 6 nominais esgotam as famílias nominais elegíveis após a união; o estrato numérico tinha 106 famílias. A correção usou somente informações públicas, antes de avaliar configurações finais. A composição é equilibrada por desenho e não proporcional ao manifesto. As famílias seguem o manifesto, com essa correção explícita de alias; não foi feita uma revisão semântica exaustiva dos 984 registros.

Tercis empíricos calculados publicamente sobre os 55 n. C1 contém n=15–662 (18 datasets), C2 n=683–3200 (19), C3 n=3511–45000 (18). C3 inclui os 15 grandes e datasets originais maiores. Também preservamos T1/T2/T3 originais e reportamos LARGE separadamente. Os cortes numéricos exatos estão em `sample_metadata.json`. A análise usa peso igual por dataset, por ε e por repetição.

| Grupo | Tipo | Datasets | n mínimo–máximo |
| --- | --- | --- | --- |
| large15 | all_nominal | 6 | 7491–28056 |
| large15 | has_numeric | 9 | 5956–45000 |
| original40 | all_nominal | 20 | 15–3511 |
| original40 | has_numeric | 20 | 47–4601 |

Os 40 IDs originais são preservados integralmente no CSV da amostra. Extras efetivamente usados:

| ID OpenML | Dataset | Família | n | Tipo |
| --- | --- | --- | --- | --- |
| 184 | kropt | kropt | 28056 | all_nominal |
| 1568 | nursery | nursery | 12958 | all_nominal |
| 46676 | WBCAtt | wbcatt | 10298 | all_nominal |
| 981 | kdd_internet_usage | kdd internet usage | 10108 | all_nominal |
| 46969 | NATICUSdroid | naticusdroid | 7491 | all_nominal |
| 43922 | mushroom | mushroom | 8124 | all_nominal |
| 45476 | timing-attack-dataset-10-micro-seconds-delay-2022-09-04 | timing_attack | 9995 | has_numeric |
| 43890 | law-school-admission-bianry | law school admission bianry | 20800 | has_numeric |
| 881 | mv | mv | 40768 | has_numeric |
| 816 | puma8NH | puma8nh | 8192 | has_numeric |
| 46515 | Financial-Risk-Assessment-Preprocessed | financial risk assessment | 15000 | has_numeric |
| 46511 | Loan_Type | loan type | 9217 | has_numeric |
| 46924 | E-CommereShippingData | e commereshippingdata | 10999 | has_numeric |
| 47151 | aztrees3 | aztrees3 | 5956 | has_numeric |
| 46468 | Give-Me-Some-Credit-Sampled | give me some credit | 45000 | has_numeric |

Loader, encoding público `tanh`, validações de schema/linhas/classes, holdout estratificado 75/25, tratamento de singleton, DP-SGD e wrapper `zero_sgd` são importados de `exp_v5/e1_e4_e5.py`. Cada repetição usa o mesmo split e a mesma semente DP de E5 (semente base 20261110), pareados entre λ, passos e clip. A semente 20261111 é usada na seleção dos extras. O bootstrap usa a função anterior: 20.000 reamostragens de datasets e semente estável; primeiro promedia repetições/ε dentro do dataset. CIs percentis de 95%, em pp. Pool principal de 8 processos, `.venv/bin/python`, `PYTHONPATH=.`, `OMP_NUM_THREADS=1` e uma thread numérica por processo; bytecode desativado. Nenhum download foi necessário.

**Desvio do limite de processos:** o ajuste auxiliar E6 do dataset substituto foi iniciado enquanto o pool E7 de oito processos já estava ativo, produzindo pico de **9 processos de ajuste por cerca de 60 s**, acima do máximo solicitado de 8. A finalização E7 do substituto usou um único processo, após terminar o pool. O desvio de execução não mudou sementes, dados ou contabilidade e está registrado em `run_metadata.json`; a grade estatística permaneceu integral.

Os 1,440 resultados compartilhados com E5 foram reproduzidos com diferença máxima de BA 0. As referências de E7 a 100 passos/clip 2 reproduzem exatamente E6 tanto para λ fixo quanto para a regra LODO.

## E6 — regra pública λ(n, ε)

Grade: λ∈{0,03; 0,01; 0,003; 0,001; 0,0003}, ε∈{0,1; 0,5; 1; 4; 16}, 100 passos, clip=2, três repetições pareadas. A regra tem cinco faixas fixadas antes da análise: n·ε<100, [100,1000), [1000,10000), [10000,100000), ≥100000. Em cada faixa, escolhe o λ com maior BA de treinamento média, com peso igual por dataset; empates favorecem λ maior. Faixas com menos de cinco datasets usam o melhor λ global de treinamento. Sem otimizar cortes ou escolher entre modelos de regra após ver os resultados.

LODO: cada uma das 55 regras é ajustada nos outros 54 datasets, removendo todas as repetições e todos os ε do dataset avaliado. E7 usa essas mesmas previsões LODO. Os ICs condicionam às previsões LODO obtidas; o bootstrap não reajusta a regra em cada sorteio, nem resolve a dependência causada pela sobreposição dos treinamentos.

| Grupo | N | BA regra (%) | Δ BA [IC95%] (pp) | Piora >1 pp |
| --- | --- | --- | --- | --- |
| geral | 55 | 51.01 | +1.83 [+0.66; +3.21] | 4/55 (7.3%) |
| epsilon=0.1 | 55 | 42.04 | +0.14 [-0.80; +1.04] | 7/55 (12.7%) |
| epsilon=0.5 | 55 | 48.27 | +1.51 [+0.25; +2.89] | 4/55 (7.3%) |
| epsilon=1 | 55 | 51.72 | +1.38 [+0.09; +2.93] | 8/55 (14.5%) |
| epsilon=4 | 55 | 54.63 | +2.17 [+0.49; +4.05] | 10/55 (18.2%) |
| epsilon=16 | 55 | 58.36 | +3.97 [+1.96; +6.27] | 5/55 (9.1%) |
| tercil=C1 | 18 | 46.40 | -0.38 [-2.06; +0.97] | 4/18 (22.2%) |
| tercil=C2 | 19 | 48.02 | +1.73 [+0.72; +2.90] | 0/19 (0.0%) |
| tercil=C3 | 18 | 58.76 | +4.15 [+1.55; +7.66] | 0/18 (0.0%) |
| faixa=LARGE | 15 | 59.65 | +4.33 [+1.31; +8.39] | 0/15 (0.0%) |

Resultados por ε e tercil (incluindo os grandes no C3):

| Grupo | N | BA regra (%) | Δ BA [IC95%] (pp) | Piora >1 pp |
| --- | --- | --- | --- | --- |
| C1/epsilon=0.1 | 18 | 39.88 | -1.29 [-3.29; +0.00] | 2/18 (11.1%) |
| C1/epsilon=0.5 | 18 | 42.72 | -0.40 [-2.63; +1.13] | 1/18 (5.6%) |
| C1/epsilon=1 | 18 | 46.80 | -1.14 [-2.91; +0.42] | 5/18 (27.8%) |
| C1/epsilon=4 | 18 | 47.04 | -1.08 [-3.79; +1.39] | 9/18 (50.0%) |
| C1/epsilon=16 | 18 | 55.57 | +2.01 [-1.04; +5.77] | 5/18 (27.8%) |
| C2/epsilon=0.1 | 19 | 33.82 | -0.16 [-1.03; +0.45] | 1/19 (5.3%) |
| C2/epsilon=0.5 | 19 | 43.21 | +0.85 [-0.15; +1.94] | 2/19 (10.5%) |
| C2/epsilon=1 | 19 | 48.48 | +0.82 [-0.17; +1.99] | 3/19 (15.8%) |
| C2/epsilon=4 | 19 | 55.91 | +2.43 [+0.65; +4.60] | 1/19 (5.3%) |
| C2/epsilon=16 | 19 | 58.67 | +4.74 [+1.46; +8.75] | 0/19 (0.0%) |
| C3/epsilon=0.1 | 18 | 52.89 | +1.87 [+0.20; +3.75] | 4/18 (22.2%) |
| C3/epsilon=0.5 | 18 | 59.16 | +4.11 [+1.44; +7.32] | 1/18 (5.6%) |
| C3/epsilon=1 | 18 | 60.08 | +4.49 [+1.66; +8.17] | 0/18 (0.0%) |
| C3/epsilon=4 | 18 | 60.88 | +5.15 [+1.90; +9.52] | 0/18 (0.0%) |
| C3/epsilon=16 | 18 | 60.82 | +5.12 [+1.94; +9.47] | 0/18 (0.0%) |

Regra final ajustada nos 55 datasets, para uso como hiperparâmetro público em benchmark futuro:

| n·ε (n total público do dataset) | λ final | Datasets de treinamento na faixa |
| --- | --- | --- |
| <100 | 0.03 | 27 |
| [100,1000) | 0.01 | 46 |
| [1000,10000) | 0.0003 | 52 |
| [10000,100000) | 0.0003 | 38 |
| ≥100000 | 0.0003 | 14 |

A regra usa n total do dataset para preservar a definição do experimento; a escala do mecanismo usa n_train. Em uma aplicação com dados privados, n deve ser público ou contabilizado separadamente. A regra final, treinada com os 55 datasets, não tem avaliação independente aqui; o resultado apresentado é LODO. Não se usa BA, classe ou metafeature privada do novo dataset para escolher λ.

Deltas globais das constantes da grade (comparações descritivas):

| λ | Δ BA [IC95%] (pp) |
| --- | --- |
| 0.0003 | +2.04 [+0.88; +3.41] |
| 0.001 | +1.80 [+0.80; +3.03] |
| 0.003 | +1.25 [+0.55; +2.00] |
| 0.01 | +0.59 [+0.04; +1.09] |
| 0.03 | +0.00 [+0.00; +0.00] |

## E7 — passos, clipping e ruído

Grade completa: passos∈{100,200,400} × clip∈{0,5;1;2;4}, ε∈{0,1;1;4}, três repetições privadas, com λ=0,03 e com a regra E6 LODO. Referência principal: H27 atual (λ=0,03, 100 passos, clip 2). A coluna Δ mesma λ isola a alteração de passos/clip, usando como referência 100 passos/clip 2 sob a mesma política de λ. Ruído zero e clean usam somente o split fixo 0, sem replicar uma medição determinística como se fossem três observações independentes.

### Política fixed003

| Passos | Clip | Δ vs H27 geral | Δ mesma λ geral | Δ ε=0,1 | Δ ε=1 | Δ ε=4 | Clean−zero geral |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 0.5 | -3.18 [-5.10; -1.49] | -3.18 [-5.11; -1.52] | -0.46 [-1.81; +0.67] | -3.77 [-6.14; -1.72] | -5.32 [-8.39; -2.60] | +11.54 [+7.49; +16.11] |
| 100 | 1.0 | -1.20 [-2.40; -0.21] | -1.20 [-2.39; -0.21] | +0.29 [-0.28; +0.85] | -1.44 [-2.88; -0.24] | -2.44 [-4.48; -0.67] | +8.47 [+4.86; +12.64] |
| 100 | 2.0 | +0.00 [+0.00; +0.00] | +0.00 [+0.00; +0.00] | +0.00 [+0.00; +0.00] | +0.00 [+0.00; +0.00] | +0.00 [+0.00; +0.00] | +4.02 [+1.29; +7.22] |
| 100 | 4.0 | -0.03 [-0.83; +0.97] | -0.03 [-0.82; +0.95] | -0.69 [-1.55; +0.08] | -0.08 [-1.03; +1.19] | +0.69 [-0.70; +2.14] | +0.78 [+0.18; +1.50] |
| 200 | 0.5 | -3.66 [-5.63; -1.93] | -3.66 [-5.63; -1.92] | -0.66 [-2.38; +1.21] | -4.72 [-7.12; -2.59] | -5.61 [-8.59; -2.85] | +11.17 [+7.17; +15.67] |
| 200 | 1.0 | -1.79 [-3.02; -0.65] | -1.79 [-3.02; -0.68] | -0.17 [-1.68; +1.52] | -2.72 [-4.27; -1.26] | -2.48 [-4.32; -0.79] | +7.55 [+4.47; +11.02] |
| 200 | 2.0 | -0.76 [-1.89; +0.42] | -0.76 [-1.88; +0.42] | -0.63 [-2.34; +1.26] | -1.56 [-3.15; +0.02] | -0.08 [-1.58; +1.45] | +1.64 [+0.34; +3.04] |
| 200 | 4.0 | -1.23 [-2.73; +0.36] | -1.23 [-2.74; +0.37] | -1.45 [-3.48; +0.65] | -2.18 [-4.29; -0.01] | -0.06 [-2.17; +2.11] | +0.39 [+0.05; +0.86] |
| 400 | 0.5 | -4.05 [-5.96; -2.27] | -4.05 [-5.95; -2.33] | -0.79 [-2.64; +1.16] | -5.72 [-8.17; -3.49] | -5.63 [-8.91; -2.66] | +11.12 [+7.17; +15.55] |
| 400 | 1.0 | -2.35 [-3.53; -1.20] | -2.35 [-3.52; -1.20] | -1.09 [-2.97; +0.85] | -3.67 [-5.45; -2.06] | -2.30 [-4.31; -0.33] | +7.39 [+4.48; +10.68] |
| 400 | 2.0 | -1.62 [-2.84; -0.32] | -1.62 [-2.83; -0.33] | -1.66 [-3.87; +0.50] | -2.94 [-4.97; -1.05] | -0.26 [-2.18; +1.69] | +1.37 [+0.17; +2.63] |
| 400 | 4.0 | -2.05 [-3.55; -0.48] | -2.05 [-3.53; -0.42] | -2.10 [-4.54; +0.26] | -3.47 [-5.93; -1.05] | -0.59 [-3.01; +1.77] | +0.37 [+0.03; +0.84] |

### Política rule_lodo

| Passos | Clip | Δ vs H27 geral | Δ mesma λ geral | Δ ε=0,1 | Δ ε=1 | Δ ε=4 | Clean−zero geral |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 0.5 | +0.42 [-0.68; +1.60] | -0.81 [-2.05; +0.31] | +0.69 [-0.74; +2.06] | +0.53 [-0.75; +1.90] | +0.04 [-1.92; +2.04] | +9.05 [+5.19; +13.32] |
| 100 | 1.0 | +0.80 [-0.32; +2.19] | -0.43 [-1.19; +0.24] | +0.48 [-0.53; +1.47] | +1.14 [-0.26; +2.88] | +0.78 [-1.05; +2.81] | +6.37 [+3.10; +10.01] |
| 100 | 2.0 | +1.23 [+0.13; +2.54] | +0.00 [+0.00; +0.00] | +0.14 [-0.83; +1.05] | +1.38 [+0.09; +2.93] | +2.17 [+0.45; +4.12] | +3.34 [+0.88; +6.31] |
| 100 | 4.0 | +0.76 [-0.44; +2.17] | -0.46 [-1.18; +0.41] | -0.60 [-1.56; +0.33] | +0.59 [-0.95; +2.34] | +2.30 [+0.38; +4.43] | +0.93 [+0.09; +1.95] |
| 200 | 0.5 | +0.55 [-0.80; +1.96] | -0.68 [-2.03; +0.66] | +0.75 [-0.98; +2.59] | -0.64 [-2.79; +1.49] | +1.54 [-0.16; +3.40] | +7.06 [+4.04; +10.26] |
| 200 | 1.0 | +0.54 [-0.65; +1.71] | -0.69 [-1.63; +0.24] | -0.13 [-1.86; +1.74] | -0.74 [-2.65; +0.98] | +2.48 [+0.92; +4.07] | +4.80 [+2.58; +7.36] |
| 200 | 2.0 | +0.62 [-0.87; +2.15] | -0.61 [-1.67; +0.49] | -0.51 [-2.30; +1.46] | -0.74 [-2.91; +1.40] | +3.09 [+1.05; +5.29] | +0.84 [-0.41; +1.96] |
| 200 | 4.0 | +0.18 [-1.55; +2.05] | -1.05 [-2.33; +0.28] | -0.98 [-2.87; +1.02] | -0.90 [-3.31; +1.57] | +2.42 [+0.23; +4.86] | +0.11 [-0.32; +0.53] |
| 400 | 0.5 | +0.88 [-0.47; +2.40] | -0.35 [-1.36; +0.76] | +0.33 [-1.32; +2.07] | -0.57 [-2.79; +1.84] | +2.89 [+1.00; +4.99] | +5.53 [+2.81; +8.56] |
| 400 | 1.0 | +0.73 [-0.72; +2.36] | -0.50 [-1.56; +0.68] | -0.01 [-1.72; +1.75] | -0.65 [-2.98; +1.87] | +2.86 [+0.84; +5.07] | +2.84 [+1.36; +4.58] |
| 400 | 2.0 | +0.37 [-1.18; +2.06] | -0.86 [-2.04; +0.42] | -0.42 [-2.14; +1.40] | -1.04 [-3.61; +1.64] | +2.56 [+0.39; +4.87] | +0.04 [-0.77; +0.71] |
| 400 | 4.0 | -0.38 [-1.96; +1.32] | -1.60 [-2.92; -0.26] | -0.59 [-2.34; +1.22] | -2.01 [-4.47; +0.49] | +1.47 [-0.78; +3.91] | -0.02 [-0.34; +0.25] |

Interpretação: com a regra LODO e clip 2, passar de 100 para 400 passos reduz clean−zero de 3,34 para 0,04 pp, enquanto o ganho privado contra H27 cai de +1,23 para +0,37 pp. A melhoria de otimização sem ruído é compensada pela perturbação DP sob orçamento total fixo. Com λ=0,03/clip 2, o gap cai de 4,02 para 1,37 pp, mas a BA privada cai 1,62 pp [−2,84; −0,32] frente a 100 passos. Não há suporte global nesta amostra para aumentar os passos da configuração recomendada.

Melhores configurações observadas (maior BA média; desempate por menos passos e menor clip):

| Grupo | Política | Passos | Clip | BA (%) | Δ vs H27 [IC95%] (pp) |
| --- | --- | --- | --- | --- | --- |
| geral | rule_lodo | 100 | 2.0 | 49.47 | +1.23 [+0.13; +2.54] |
| epsilon=0.1 | rule_lodo | 200 | 0.5 | 42.66 | +0.75 [-0.98; +2.59] |
| epsilon=1 | rule_lodo | 100 | 2.0 | 51.72 | +1.38 [+0.09; +2.93] |
| epsilon=4 | rule_lodo | 200 | 2.0 | 55.55 | +3.09 [+1.05; +5.29] |

Decomposição no mesmo split fixo (clean−privado = clean−zero + zero−privado). Cada termo usa seu próprio IC bootstrap por dataset; os limites dos ICs não devem ser somados:

| Grupo | Configuração | BA clean / zero / privada (%) | Clean−zero [IC95%] pp | Zero−privado [IC95%] pp |
| --- | --- | --- | --- | --- |
| geral | H27 atual | 59.84 / 55.82 / 48.13 | +4.02 [+1.27; +7.23] | +7.69 [+4.95; +10.77] |
| geral | Configuração recomendada | 61.41 / 58.07 / 49.23 | +3.34 [+0.87; +6.22] | +8.84 [+5.87; +12.18] |
| epsilon=0.1 | H27 atual | 59.84 / 55.82 / 42.41 | +4.02 [+1.32; +7.21] | +13.41 [+8.64; +18.50] |
| epsilon=0.1 | Configuração recomendada | 60.57 / 56.54 / 42.53 | +4.03 [+1.35; +7.13] | +14.00 [+9.08; +19.23] |
| epsilon=1 | H27 atual | 59.84 / 55.82 / 50.15 | +4.02 [+1.29; +7.22] | +5.67 [+2.48; +9.31] |
| epsilon=1 | Configuração recomendada | 61.79 / 58.60 / 51.62 | +3.19 [+0.64; +6.17] | +6.98 [+3.27; +11.29] |
| epsilon=4 | H27 atual | 59.84 / 55.82 / 51.82 | +4.02 [+1.29; +7.14] | +4.00 [+1.90; +6.36] |
| epsilon=4 | Configuração recomendada | 61.86 / 59.07 / 53.53 | +2.78 [+0.43; +5.57] | +5.54 [+2.90; +8.62] |

Clean é `fit_clean_softmax` existente, λ correspondente, tolerância 1e−5 e limite público de norma sqrt(p_original+1), minimizando a perda regularizada. Não é o máximo de BA de teste. O gap clean−zero positivo mede perda de BA associada conjuntamente a clipping e otimização finita; pode ser negativo. Não identifica isoladamente o efeito de clipping. O arquivo `E7_fixed_split_gaps.csv` contém clean−zero e zero−privado no mesmo split, permitindo decompor clean−privado. Os ajustes clean e sem ruído são diagnósticos não DP; ledgers associados aos sem ruído mostram somente a calibração contrafactual.

## Auditoria de privacidade e integridade

Todos os **16,005 registros privados** passaram `ledger.verify()` e auditoria de igualdade do ε total solicitado; erro absoluto máximo **1.42e-14**. δ=10⁻⁶ em todos os ajustes. Foram persistidos **2,052 ledgers completos**, ligados por SHA-256. As 3,960 condições zero-noise estão marcadas `is_dp_release=False` e `ledger_verified=False` para não atribuir garantia DP ao diagnóstico.

A família substituída permaneceu nos payloads da execução provisória já iniciada. Seus 75 registros privados E6, 216 privados E7 e 72 diagnósticos zero-noise estão preservados em `parts/`, excluídos de todas as médias e CIs finais. A auditoria adicional também verificou esses ajustes: **16,296 registros privados incluindo os descartados**. `provisional_before_alias_correction/` preserva a consolidação E7 anterior; `alias_correction_verification.json` comprova que as 162 escolhas de λ E7 dos 54 datasets mantidos não mudaram, permitindo reutilização exata.

Contabilidade nativa preservada: ρ_total = (sqrt(log(1/δ)+ε)−sqrt(log(1/δ)))²; ρ_step=ρ_total/T, sensibilidade L2=2·clip/n_train, σ=(2·clip/n_train)/sqrt(2ρ_step). Logo aumentar T aumenta σ por passo como sqrt(T), dividindo o mesmo orçamento, sem amplificação por subsampling. λ não muda o ledger. Passos ou clip diferentes **mudam o ledger completo** (número de liberações, sensibilidade e/ou σ); isto é marcado por `release_schedule_changed=True`. Não houve mudança de método contábil ou orçamento total (`accounting_method_changed=False`, `total_budget_identical=True`).

O ε refere-se a cada treinamento individual. A execução/divulgação conjunta de todas as variantes, repetições ou a seleção baseada em dados privados requer composição adicional; este estudo usa datasets públicos. BA de teste, holdout estratificado por rótulo, ajuste da regra, zero-noise e clean não constituem novas liberações DP certificadas. A recomendação pode ser congelada e aplicada a um novo dataset com n/ε públicos, sem tuning privado adicional.

Integridade: **20,007 arquivos preexistentes** verificados por tamanho/mtime, com SHA-256 adicional para fontes/resultados textuais e `.git/`: nenhum foi alterado. Não houve escrita em `dpmeta/`, arquivos anteriores, `.git/` ou no projeto v4. Código novo somente em `exp_v5/`; saídas somente em `results/exp_v5/e6_e7/`. A configuração de cache de fallback também aponta para esta pasta. Nenhum comando que altere o estado git foi executado.

## Recomendação concreta e limitações

Para uma opção futura no benchmark completo: **DP-SGD full batch, 100 passos, clip=2, λ pela regra pública final de E6 acima**, δ=10⁻⁶, mesmo ρ_total por ε, aceleração/tamanho de passo nativos. Parâmetros exatos em `recommended_configuration.json`. A regra final E6 está preservada em `E6_final_public_rule.json`.

Estudo exploratório, 55 datasets e somente três repetições; estratificação equilibra tipos e acrescenta deliberadamente datasets grandes. Muitos testes e escolha do melhor na mesma amostra geram otimismo; os ICs são pontuais, sem correção por múltiplas comparações, e não são ICs pós-seleção. E6 tem exclusão por dataset no ajuste da regra, mas E7 seleciona passos/clip usando todos os datasets; validar essa configuração congelada no benchmark completo ou em famílias novas antes de adotá-la. A amostra não permite atribuir causalmente efeitos a n, separado de dimensão, classes ou família. O clean fornece ótimo da perda regularizada aproximado, sem promessa de maior BA.

A constante λ=0,0003 teve ganho descritivo E6 de +2,04 pp [+0,88; +3,41], comparado a +1,83 pp da regra LODO. Este estudo não demonstra superioridade da forma dependente de n·ε sobre essa constante; a escolha da constante pela grade usa a própria amostra. Incluí-la como controle congelado no benchmark futuro ajudará a verificar se a complexidade da regra é necessária.

A extrapolação para n>50000 ou ε fora de [0,1;16] não foi validada. E7 examina somente ε∈{0,1;1;4}; a melhor configuração nesse subconjunto não garante o mesmo comportamento em ε=0,5 ou 16. Os ganhos dos datasets grandes não justificam alterar o mecanismo de privacidade ou tratar n privado como público.

## Artefatos e reprodução

`sample_E6_E7.csv`: amostra completa; `large_reserve_order.csv`: sorteio elegível; `E6_runs.csv`/`E7_runs.csv`: condições individuais com sementes, tempo e auditoria; `parts/*_ledgers.json`: ledgers completos; `E6_lodo_predictions.csv` e `E6_lodo_rules.json`: previsões/regras por fold; `*_bootstrap_summary.csv`: tabelas completas por ε, tercil, tamanho e tipo; `E7_fixed_split_gaps.csv`: decomposição no split fixo; `E7_exploratory_best.csv`: vencedores globais e por política; `final_verification.json` e `file_integrity.json`: verificações.

Reprodução, em uma pasta de resultados vazia para preservar a regra de não sobrescrever arquivos existentes:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python exp_v5/e6_e7.py --stage sample
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python exp_v5/e6_e7.py --stage E6 --workers 8
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python exp_v5/e6_e7.py --stage E7 --workers 8
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python exp_v5/summarize_e6_e7.py
```
