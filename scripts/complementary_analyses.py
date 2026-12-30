"""Análises complementares pós-hoc; não alteram a análise confirmatória congelada.

Lê só resultados já salvos: não treina modelos nem abre bases novas.
Executar da raiz: python scripts/complementary_analyses.py
"""
from pathlib import Path
import json
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1] / 'results'
D = R / 'dissertation'
NBC, SGD = 'categorical_naive_bayes__laplace_histograms_b8u', 'softmax__dp_sgd_clip2_lam0003'
rng = np.random.default_rng(20261221)
B = 20000

def boot(v):
    v = np.asarray(v)
    return np.concatenate([v[rng.integers(len(v), size=(500, len(v)))].mean(1) for _ in range(B // 500)])

def est(v):
    v = np.asarray(v)
    return {'n': len(v), 'media_pp': 100 * v.mean(), 'ic95_pp': (100 * np.quantile(boot(v), [.025, .975])).tolist()}

def familia(s, df):
    """Média por base e depois por família; vazio é o grupo sem nome do manifesto."""
    return s.groupby([df.family_id.fillna('NA'), df.dataset_id]).mean().groupby(level=0).mean()

out = {'descricao': 'Exploratório e pós-hoc. Peso igual por família; IC95% percentil por bootstrap de famílias.',
       'semente': 20261221, 'reamostragens': B}

# 1. Desenvolvimento: ganho por família, concentração e melhor fixa escolhida no treino.
o = pd.read_csv(D / 'outer_predictions.csv')
g = familia(o.best_fixed_regret - o.selector_regret, o)
assert len(g) == 667 and abs(100 * g.mean() - 1.426) < 5e-4
topo = g.sort_values(ascending=False)
out['concentracao_interna'] = {'positivas': int((g > 1e-12).sum()), 'nulas': int((g.abs() <= 1e-12).sum()),
    'negativas': int((g < -1e-12).sum()), 'parcela_10pct_maiores': topo[:67].sum() / g.sum()}

L = pd.read_csv(R / 'experiments/lodo_15_preds/lodo_predictions.csv.gz')
L = L[L.variant.str.contains('resid', case=False)].assign(fam=lambda x: x.fam.fillna('NA'))
ch = ['fam', 'dataset_id', 'epsilon']
P, Y = (L.pivot(index=ch, columns='pipeline', values=c) for c in ('pred', 'private_ba'))
F = lambda x: x.groupby(level=[0, 1]).mean().groupby(level=0).mean()
fixas = F(Y); treino = fixas.sum() - fixas          # soma sem a família de teste
escolhida = treino.idxmax(axis=1)
out['melhor_fixa_no_treino'] = escolhida.value_counts().to_dict()
assert set(escolhida) == {SGD}

# 2. Retorno e limiar reescolhidos sem a família de teste (portfólio mantido).
def politica(ret, tau):
    a = P.to_numpy().argmax(1); f = P.columns.get_loc(ret); i = np.arange(len(P))
    return F(pd.Series(Y.to_numpy()[i, np.where(P.to_numpy()[i, a] - P.to_numpy()[:, f] > tau, a, f)], index=P.index))
A = pd.DataFrame({(r, t): politica(r, t) for r in (NBC, SGD) for t in (0, .005, .01, .02, .03, .05)})
base = fixas[NBC]
assert abs(100 * (A[(NBC, .02)] - base).mean() - 1.426) < 5e-4
M = A.to_numpy(); pick = (M.sum(0) - M).argmax(1)
aninhado = M[np.arange(len(M)), pick]
out['retorno_e_limiar_aninhados'] = {**est(aninhado - base.to_numpy()),
    'escolhas': {str(A.columns[k]): int(n) for k, n in zip(*np.unique(pick, return_counts=True))}}
ot = []
for _ in range(5000):
    w = rng.integers(len(M), size=len(M)); s = M[w].mean(0); j = s.argmax(); ot.append(s[j] - M[:, j].mean() - (base.to_numpy()[w].mean() - base.mean()))
out['otimismo_retorno_e_limiar_pp'] = 100 * float(np.mean(ot))

# 3. Oráculo em repetições separadas (calculado por analyze_supplementary.py).
q = pd.read_csv(D / 'noisy_oracle.csv').query("reference=='b8u' and estimand=='equal_family'").set_index('scheme')
out['oraculo'] = {k: (100 * q.loc[k, ['mean', 'ci_low', 'ci_high']].astype(float)).tolist() for k in q.index}
out['fracao_do_oraculo'] = {k: 1.426 / v[0] for k, v in out['oraculo'].items()}

# 4. Descritores sem proteção contra modo público; custo de reservar 10% do orçamento.
m = pd.read_csv(D / 'modes/outer_predictions.csv')
p = m.pivot_table(index=[m.family_id.fillna('NA').rename('family_id'), 'dataset_id', 'epsilon'], columns='feature_mode', values='selector_regret').reset_index()
out['privilegiado_menos_publico'] = est(familia(p.public_plus_dp - p.research_privileged, p))
rg = {e: 100 * familia(x.public_plus_dp, x).mean() for e, x in p.groupby('epsilon') if e in (1, 2)}
out['custo_10pct_de_eps2_pp'] = {'regret_publico_pp': rg, 'interpolacao_log': (rg[1] - rg[2]) * float(np.log2(2 / 1.8))}

# 5. Regra de um limiar congelada em 11/11/2026, aplicada às 31 famílias externas.
S = R / 'holdout-external/analysis'
c = pd.concat(pd.read_csv(f) for f in [R / 'holdout-external/confirmatory/conditions.csv',
    R / 'holdout-external/kaggle/confirmatory/conditions.csv', R / 'holdout-openml/confirmatory/conditions.csv'])
col = [x for x in c.columns if 'private' in x and ('ba' in x or 'balanced' in x)][0]
W = c.groupby(['dataset_id', 'epsilon', 'pipeline'])[col].mean().unstack()[[NBC, SGD]].reset_index()
e = pd.read_csv(S / 'combined/predictions.csv').merge(W, on=['dataset_id', 'epsilon']).merge(
    pd.read_csv(S / 'combined_manifest.csv')[['dataset_id', 'n_features', 'n_nominal_features']], on='dataset_id')
assert len(e) == 248 and (e[NBC] - e.b8u_ba).abs().max() < 1e-9
regras = json.loads((D / 'rules/frozen_rules.json').read_text())
r = np.log10(e.n_instances * e.epsilon / (e.n_features + 1)); nominal = e.n_features == e.n_nominal_features
out['regra_externa'] = {}
for nome, volta in (('R1', False), ('R1+nom', nominal)):
    _, razao, lim, _, op, _ = regras[nome]['config']
    assert razao == 'nε/(d+1)' and op == SGD
    ba = e[SGD].where((r < lim) & ~pd.Series(volta, e.index), e[NBC])
    out['regra_externa'][nome] = {'limiar_log10': lim, 'regra_menos_nbc': est(familia(ba - e[NBC], e)),
        'seletor_menos_regra': est(familia(e.gbm15_ba - ba, e))}

# 6. Queda do ganho entre as famílias internas elegíveis e as externas.
mf = pd.read_csv(D / 'development_manifest.csv')
ok = mf[mf.n_instances.between(200, 50000) & mf.n_classes.between(2, 30) & (mf.n_encoded_features <= 512)].dataset_id
oi = o[o.dataset_id.isin(ok)]
gi = familia(oi.best_fixed_regret - oi.selector_regret, oi); ge = familia(e.gbm15_ba - e[NBC], e)
out['queda_interno_externo'] = {'familias_internas': len(gi), 'media_pp': 100 * (gi.mean() - ge.mean()),
    'ic95_pp': (100 * np.quantile(boot(gi) - boot(ge), [.025, .975])).tolist()}

(R / 'complementary/analyses.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=2, ensure_ascii=False))
