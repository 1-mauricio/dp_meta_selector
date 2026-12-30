"""Gera tables/recortes.tex, regime-sinal.tex e regime-externo.tex a partir dos escores já avaliados.

Uso, da raiz: python scripts/gain_cutouts.py (grava em results/complementary/).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/complementary"
PRED = ROOT / "results/dissertation/outer_predictions.csv"
NBC = "categorical_naive_bayes__laplace_histograms_b8u"
SGD = "softmax__dp_sgd_clip2_lam0003"
EXT = [ROOT / "results" / x / "confirmatory/conditions.csv"
       for x in ("holdout-openml", "holdout-external", "holdout-external/kaggle")]
SUP = ROOT / "results/holdout-external/analysis"
FAIXAS = [(r"$\leq1$", 0, 1), ("1--10", 1, 10), ("10--100", 10, 100),
          ("100--1.000", 100, 1000), ("$>$1.000", 1000, np.inf)]
SEED = 20261216


def familia(frame, col):
    """Média por conjunto, depois por família, em p.p., com IC95% por bootstrap de famílias."""
    f = 100 * frame.groupby(["family_id", "dataset_id"])[col].mean().groupby("family_id").mean().to_numpy()
    b = np.random.default_rng(SEED).choice(f, (20000, len(f))).mean(axis=1)
    return len(f), f.mean(), *np.percentile(b, [2.5, 97.5])


def por_dimensao(nome, q, p, raz):
    """Dentro de 10 < n*eps/p <= 100, SGD-const - NBC-uniforme por dimensão codificada (texto da Seção 4.6)."""
    for rotulo, a, b in [("p<=10", 0, 10), ("10<p<=50", 10, 50), ("p>50", 50, np.inf)]:
        r = familia(q[(raz > 10) & (raz <= 100) & (p > a) & (p <= b)], "dif")
        print(f"{nome}, faixa 10-100, {rotulo}: {r[0]} famílias, {ic(r)}")


def br(v, casas=2):
    texto = f"{v:.{casas}f}".replace(".", ",")
    return texto.lstrip("-") if float(f"{v:.{casas}f}") == 0 else texto.replace("-", "$-$", 1)


def ic(r):
    return f"{br(r[1])} [{br(r[2])}; {br(r[3])}]"


def tabela(nome, legenda, colunas, cabecalho, linhas, nota):
    corpo = "\n".join(" & ".join(x) + r" \\" for x in linhas)
    (OUT / f"{nome}.tex").write_text(rf"""\begin{{table}}[htbp]
\centering
\caption{{{legenda}}}
\label{{tab:{nome}}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\renewcommand{{\arraystretch}}{{1.12}}
\begin{{tabular}}{{{colunas}}}
\toprule
{cabecalho} \\\midrule
{corpo}
\bottomrule
\end{{tabular}}

\par\smallskip{{\footnotesize Fonte: elaboração do autor a partir dos resultados experimentais. {nota}}}
\end{{table}}
""")


def main():
    m = pd.read_csv(ROOT / "results/dissertation/development_manifest.csv").drop_duplicates("dataset_id")
    m = m.set_index("dataset_id")
    c = pd.read_csv(ROOT / "results/portfolio-984-sgd/conditions_15.csv",
                    usecols=["dataset_id", "epsilon", "pipeline", "repetition", "private_ba", "best_clean_portfolio_ba"])
    assert len(c) == 350280 and c.pipeline.nunique() == 15
    p = pd.read_csv(PRED)
    p["family_id"] = p.family_id.fillna("sem_nome").astype(str)
    p["ganho"] = p.best_fixed_regret - p.selector_regret
    n, dim, k = (p.dataset_id.map(m[x]) for x in ("n_instances", "n_encoded_features", "n_classes"))
    # Definição do Cap. 3, por condição: melhor BA limpa das 12 opções originais, média das repetições.
    limpa = c.groupby(["dataset_id", "epsilon"]).best_clean_portfolio_ba.mean()
    info = pd.Series(limpa.loc[list(zip(p.dataset_id, p.epsilon))].to_numpy(), p.index) - 1 / k > 0.02

    todos = familia(p, "ganho")
    assert todos[0] == 667 and abs(todos[1] - 1.426) < 5e-4, todos
    linhas = []
    for rotulo, mask in [
        ("Corpus completo", n > 0),
        (r"$n\geq200$", n >= 200),
        ("Critérios da avaliação externa", n.between(200, 50000) & k.between(2, 30) & (dim <= 512)),
        ("Fora do acaso sem DP", info),
        (r"Fora do acaso sem DP e $n\geq200$", info & (n >= 200)),
    ]:
        r = familia(p[mask], "ganho")
        linhas.append([rotulo, str(p[mask].dataset_id.nunique()), str(r[0]), ic(r)])
    tabela("recortes", "Ganho do seletor sobre NBC-uniforme em recortes do desenvolvimento (LODO).",
           "lrrr", r"Recorte & Conjuntos & Famílias & Ganho (p.p.) [IC95\%]", linhas,
           r"Os recortes só filtram a avaliação; o seletor não foi retreinado. Critérios externos: 200 a 50.000 "
           r"instâncias, 2 a 30 classes e até 512 atributos codificados. Fora do acaso: condições em que a "
           r"melhor BA sem ruído das 12 opções originais passa de $1/k$ em mais de 2 p.p., com $k$ classes; a contagem de "
           r"conjuntos inclui os que têm ao menos uma dessas condições. IC95\%: \textit{bootstrap} de famílias, 20.000 reamostragens.")

    w = c.groupby(["dataset_id", "epsilon", "pipeline"]).private_ba.mean().unstack()
    q = p.merge(w.reset_index(), on=["dataset_id", "epsilon"])
    q["dif"] = q[SGD] - q[NBC]
    q["sgd"] = q.selector_pipeline.str.contains("dp_sgd")
    raz = q.dataset_id.map(m.n_instances) * q.epsilon / q.dataset_id.map(m.n_encoded_features)
    por_dimensao("desenvolvimento", q, q.dataset_id.map(m.n_encoded_features), raz)
    linhas = []
    for rotulo, a, b in FAIXAS:
        x = q[(raz > a) & (raz <= b)]
        r = familia(x, "dif")
        linhas.append([rotulo, f"{len(x):,}".replace(",", "."), str(r[0]), ic(r), br(100 * x.sgd.mean(), 1),
                       ic(familia(x, "ganho"))])
    tabela("regime-sinal", r"DP-SGD com $\lambda$ constante contra NBC-uniforme e comportamento do seletor por faixa de $n\varepsilon/p$.",
           "lrrrrr", r"$n\varepsilon/p$ & Condições & Famílias & \shortstack{SGD-const. $-$ NBC-uniforme\\(p.p.) [IC95\%]} & "
           r"\shortstack{Seletor escolhe\\DP-SGD (\%)} & \shortstack{Ganho do seletor\\(p.p.) [IC95\%]}", linhas,
           r"Desenvolvimento, 973 conjuntos; $p$ é a dimensão codificada. Uma família pode aparecer em várias faixas. "
           r"A coluna de escolha soma as cinco variantes de DP-SGD, com peso igual por condição. Cortes definidos após a "
           r"análise principal. IC95\%: \textit{bootstrap} de famílias, 20.000 reamostragens.")

    man = pd.read_csv(SUP / "combined_manifest.csv").set_index("dataset_id")
    e = pd.concat(pd.read_csv(x) for x in EXT)
    assert len(e) == 11160 and e.dataset_id.nunique() == 31
    we = e.groupby(["dataset_id", "epsilon", "pipeline"]).private_ba.mean().unstack()
    g = pd.read_csv(SUP / "combined/predictions.csv").merge(we.reset_index(), on=["dataset_id", "epsilon"])
    assert abs(familia(g, "gain_b8u")[1] - 0.283) < 5e-4 and np.allclose(g[NBC], g.b8u_ba)
    g["dif"] = g[SGD] - g[NBC]
    raz = g.dataset_id.map(man.n_instances) * g.epsilon / g.dataset_id.map(man.n_encoded_features)
    por_dimensao("externo", g, g.dataset_id.map(man.n_encoded_features), raz)
    print("externo, todas as faixas, SGD-const - NBC:", ic(familia(g, "dif")))
    linhas = []
    for rotulo, a, b in FAIXAS:
        x = g[(raz > a) & (raz <= b)]
        if len(x):
            r = familia(x, "dif")
            linhas.append([rotulo, str(len(x)), str(r[0]), ic(r), ic(familia(x, "gain_b8u"))])
    tabela("regime-externo", r"As mesmas faixas de $n\varepsilon/p$ nas 31 famílias externas.",
           "lrrrr", r"$n\varepsilon/p$ & Condições & Famílias & \shortstack{SGD-const. $-$ NBC-uniforme\\(p.p.) [IC95\%]} & "
           r"\shortstack{Ganho do seletor\\(p.p.) [IC95\%]}", linhas,
           r"OpenML + UCI + Kaggle, 31 famílias. Análise posterior à abertura dos dados externos, com os cortes da "
           r"Tabela~\ref{tab:regime-sinal}; não integra os contrastes do protocolo. IC95\%: \textit{bootstrap} de famílias, "
           r"20.000 reamostragens.")
    acaso = (w.max(axis=1) - 1 / m.n_classes.reindex(w.index.get_level_values(0)).to_numpy() <= 0.02).mean()
    print(f"condições em que nenhuma opção privada passa de 2 p.p. acima do acaso: {100 * acaso:.1f}%")


if __name__ == "__main__":
    main()
