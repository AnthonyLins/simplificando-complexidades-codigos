# Estatística sem medo
# Capítulo 11 (Mão na massa: Estatística com Python), Seção 11.5 Qui-quadrado
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import pandas as pd
from scipy import stats

tab = pd.DataFrame({"comprou": [180, 150, 30],
                    "nao_comprou": [820, 350, 170]},
                   index=["mobile", "desktop", "tablet"])
res = stats.chi2_contingency(tab)
print(f"χ² = {res.statistic:.2f} | gl = {res.dof} | "
      f"p = {res.pvalue:.2e}")
print("Esperados se não houvesse associação:")
esp = pd.DataFrame(res.expected_freq, index=tab.index,
                   columns=tab.columns)
print(esp.round(1))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# χ² = 33.94 | gl = 2 | p = 4.27e-08
# Esperados se não houvesse associação:
#          comprou  nao_comprou
# mobile     211.8        788.2
# desktop    105.9        394.1
# tablet      42.4        157.6
