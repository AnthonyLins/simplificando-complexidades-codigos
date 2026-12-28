# Estatística sem medo
# Capítulo 11 (Mão na massa: Estatística com Python), Seção 11.3 Intervalo de confiança e teste A/B
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import (
    proportions_ztest, confint_proportions_2indep,
    proportion_effectsize)
from statsmodels.stats.power import NormalIndPower

# 1) IC de 95% para o tempo médio de sessão (min)
sessao = np.array([4.2, 5.1, 3.8, 6.0, 4.9, 5.5,
                   4.4, 5.8, 3.9, 5.2, 4.7, 6.3])
li, ls = stats.t.interval(0.95, df=len(sessao) - 1,
                          loc=sessao.mean(),
                          scale=stats.sem(sessao))
print(f"Média = {sessao.mean():.2f} | IC 95% = "
      f"[{li:.2f} ; {ls:.2f}]")

# 2) Teste A/B: botão B (laranja) x botão A (verde)
z, p = proportions_ztest([156, 120], [2400, 2400])
print(f"z = {z:.3f} | p-valor = {p:.4f}")
a, b = confint_proportions_2indep(156, 2400, 120, 2400,
                                  method="wald")
print(f"IC 95% da diferença: [{a*100:.2f} ; {b*100:.2f}] p.p.")

# 3) Visitantes por grupo para detectar 5% -> 6%
h = proportion_effectsize(0.06, 0.05)
n = NormalIndPower().solve_power(effect_size=h,
                                 alpha=0.05, power=0.8)
print(f"n por grupo ≈ {np.ceil(n):.0f}")

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# Média = 4.98 | IC 95% = [4.46 ; 5.50]
# z = 2.232 | p-valor = 0.0256
# IC 95% da diferença: [0.18 ; 2.82] p.p.
# n por grupo ≈ 8143
