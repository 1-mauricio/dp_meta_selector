# Emenda operacional datada — ordenação de saídas exploratórias

Data UTC: 2026-11-11T21:39:35.189524+00:00.

Protocolo original preservado: SHA256 `66933d771548a8048b38c5952dbc4a9e1675c31694421c0b39d5063af5dfc183`.

A função de análise gravou `confirmatory/exploratory_strata.csv` imediatamente após salvar a primária, caudas e secundários da etapa 4, antes da complementação das 41 famílias na etapa 5. Esses estratos por epsilon, n e tipo de atributo deveriam integrar a etapa 5 na ordem solicitada. Esse é um desvio de ordenação da saída exploratória.

Tudo que depende desses estratos é exploratório, como já marcado no campo `exploratory=True`. Nenhum modelo, feature, hiperparâmetro, fallback, amostra, desfecho primário, inferência de caudas ou secundário depende deles. A extensão antiga permanece separada e exploratória. Nenhuma decisão foi retunada.

A semente base 20260918 foi herdada da rotina existente `external_confirmation` (a mesma do benchmark do holdout antigo), com namespaces originais; a semente de seleção/bootstrap é 20261111. A escolha foi registrada no LOG.md antes dos resultados. O catálogo ativo e as convenções sign-flip/CVaR também foram documentados antes dos resultados.

## Continuação privada da extensão exploratória — 2026-11-11T22:31:21.896588+00:00

A execução canônica da etapa 5 foi interrompida deliberadamente: além da BA privada prescrita, o runner calcula ajustes limpos auxiliares de softmax com número público de iterações que pode superar 100 mil em bases largas. Essas métricas não entram em nenhum desfecho V5.1.

A continuação aditiva `private_extension.py` preserva os commits canônicos completos e usa, nos pendentes, os mesmos arrays, splits, sementes, regularizações, kernel privado, scoring e accounting do runner original. Exige alinhamento bit a bit de 54 condições (três datasets, três epsilon, três repetições, duas opções) antes dos pendentes. O código de dpmeta e o executor canônico permanecem intactos.

Os ajustes limpos auxiliares dos pendentes não são executados e suas métricas ficam ausentes/nulas, com `clean_metrics_evaluated=False`; nenhuma BA limpa ou regret é copiado ou fabricado. Somente BA privada entra na análise prescrita. Os 8 workers, OMP_NUM_THREADS=1, guarda de disco e retomada atômica são preservados.

Tudo que depende dessa mudança é exploratório (o holdout antigo já era explicitamente exploratório). A confirmação nova já concluída, os seletores, os hiperparâmetros, o desfecho e a inferência primários não dependem da mudança. Não haverá seleção ou substituição de datasets por desempenho.
