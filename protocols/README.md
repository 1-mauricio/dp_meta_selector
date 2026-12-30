# Protocolos

Os três protocolos estão com o conteúdo original, byte a byte, e podem ser
conferidos com os hashes registrados:

```sh
shasum -a 256 protocols/*.md
cat protocols/*.sha256
```

| Arquivo aqui | Nome original | Situação |
|---|---|---|
| `CONFIRMATORY_PROTOCOL_FINAL.md` | `CONFIRMATORY_PROTOCOL_V5_1.md` | executado |
| `CONFIRMATORY_PROTOCOL_EXTERNAL_AMENDMENT.md` | `CONFIRMATORY_PROTOCOL_V5_1_AMENDMENT_EXTERNAL.md` | executado |
| `CONFIRMATORY_PROTOCOL_V5_2_EXTERNAL.md` | o mesmo | congelado, sem resultados neste repositório |

Os protocolos usam os nomes internos da época. Equivalência com os nomes públicos:

| No protocolo | Neste repositório |
|---|---|
| v5.1 | GBM-15 (seletor final) |
| v5 | GBM-13 |
| RF v4 | RF-12 |
| `exp_v5/` | `experiments/` |
| `results/holdout-v5_1/` | `results/holdout-openml/` |
| `results/holdout-v5_1-external/` | `results/holdout-external/` |
| `results/portfolio-984-v5-sgd/` | `results/portfolio-984-sgd/` |
| `v5_1.joblib`, `v5.joblib`, `v4_rf.joblib` | `gbm15.joblib`, `gbm13.joblib`, `rf12.joblib` |
