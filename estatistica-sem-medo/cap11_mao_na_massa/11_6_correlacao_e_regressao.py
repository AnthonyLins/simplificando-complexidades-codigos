# Estatística sem medo
# Capítulo 11 (Mão na massa: Estatística com Python), Seção 11.6 Correlação e regressão
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
from scipy import stats

carga = np.array([1.1, 1.5, 1.8, 2.0, 2.4, 2.7,
                  3.0, 3.3, 3.8, 4.2, 4.9, 5.5])
rejeicao = np.array([22, 30, 26, 35, 31, 42,
                     36, 45, 41, 50, 48, 60])

r = stats.pearsonr(carga, rejeicao).statistic
rho = stats.spearmanr(carga, rejeicao).statistic
tau = stats.kendalltau(carga, rejeicao).statistic
print(f"Pearson r = {r:.3f} | Spearman = {rho:.3f} | "
      f"Kendall = {tau:.3f}")

reg = stats.linregress(carga, rejeicao)
print(f"Reta: rejeição = {reg.intercept:.2f} "
      f"+ {reg.slope:.2f} × carga")
print(f"R² = {reg.rvalue**2:.3f}")
prev = reg.intercept + reg.slope * 3.5
print(f"Previsão para 3,5 s: {prev:.1f}% de rejeição")

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# Pearson r = 0.939 | Spearman = 0.944 | Kendall = 0.818
# Reta: rejeição = 16.25 + 7.49 × carga
# R² = 0.882
# Previsão para 3,5 s: 42.5% de rejeição
