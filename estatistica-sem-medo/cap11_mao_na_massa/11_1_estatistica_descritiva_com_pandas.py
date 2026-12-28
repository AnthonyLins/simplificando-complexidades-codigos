# Estatística sem medo
# Capítulo 11 (Mão na massa: Estatística com Python), Seção 11.1 Estatística descritiva com pandas
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import pandas as pd

# Latência (ms) de 10 chamadas à API de pagamentos
lat = pd.Series([120, 125, 128, 128, 130, 131, 135, 138, 142, 450],
                name="latencia_ms")

print(lat.describe().round(2))    # resumo de uma vez só
print("Moda:", lat.mode().tolist())
print("Variância:", round(lat.var(), 2))  # usa n-1 por padrão
cv = lat.std() / lat.mean() * 100
print("CV (%):", round(cv, 1))

# Outliers pela regra do IQR
q1, q3 = lat.quantile([0.25, 0.75])
lim_sup = q3 + 1.5 * (q3 - q1)
print("Limite superior:", lim_sup)
print("Outliers:", lat[lat > lim_sup].tolist())

# Percentis usados em SLOs
p95, p99 = lat.quantile([0.95, 0.99])
print("p95 =", round(p95, 1), "| p99 =", round(p99, 1))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# count     10.00
# mean     162.70
# std      101.15
# min      120.00
# 25%      128.00
# 50%      130.50
# 75%      137.25
# max      450.00
# Name: latencia_ms, dtype: float64
# Moda: [128]
# Variância: 10230.46
# CV (%): 62.2
# Limite superior: 151.125
# Outliers: [450]
# p95 = 311.4 | p99 = 422.3
