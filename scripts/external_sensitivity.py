"""Sensibilidades pós-hoc; não altera a análise confirmatória congelada."""
from pathlib import Path
import csv,json,numpy as np
RESULTS=Path(__file__).resolve().parents[1]/'results'
ROOT=RESULTS/'holdout-external/analysis'
m=list(csv.DictReader((ROOT/'combined_manifest.csv').open()))
g={r['family_id']:float(r['gain_b8u'])*100 for r in csv.DictReader((ROOT/'combined/family_gains.csv').open())}
u={r['family_id'] for r in m if r['kaggle_ref'].startswith('rabieelkharoua/')}
assert len(g)==31 and len(u)==10
rng=np.random.default_rng(20261113)
def estimate(vals):
 a=np.array(vals);b=a[rng.integers(len(a),size=(20000,len(a)))].mean(axis=1)
 return {'n':len(a),'mean_pp':float(a.mean()),'ci95_percentile_pp':np.quantile(b,[.025,.975]).tolist()}
r={'description':'Sensibilidades exploratórias pós-hoc. ICs condicionais aos agrupamentos supostos; sem inferência confirmatória nova. Uploader não prova origem comum nem caráter sintético. Exclusão por uploader não equivale a excluir todos os sintéticos.','seed':20261113,'bootstrap_samples':20000,'uploader_count':len(u),'primary_recomputed':estimate(list(g.values())),'exclude_uploader':estimate([v for k,v in g.items() if k not in u]),'collapse_uploader':estimate([v for k,v in g.items() if k not in u]+[np.mean([g[k] for k in u])]),'leave_one_out':{k:float(np.mean([v for j,v in g.items() if j!=k])) for k in g}}
(RESULTS/'complementary/external_sensitivity.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)); print(json.dumps(r,indent=2,ensure_ascii=False))
