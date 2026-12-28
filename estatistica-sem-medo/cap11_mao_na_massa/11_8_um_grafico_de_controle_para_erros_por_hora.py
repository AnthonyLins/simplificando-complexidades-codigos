# Estatística sem medo
# Capítulo 11 (Mão na massa: Estatística com Python), Seção 11.8 Um gráfico de controle para erros por hora
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
from scipy import stats

# Erros 500 por hora nas últimas 72 horas
erros = np.random.default_rng(21).poisson(4, 72)
erros[58], erros[59] = 13, 11      # pico após um deploy

lam = 4                            # taxa histórica
lsc = lam + 3 * np.sqrt(lam)       # limite superior (c-chart)
print("Limite superior:", lsc)
print("Horas fora do limite:", np.where(erros > lsc)[0])
# Chance de ver 13 ou mais erros por puro acaso
print(f"P(X >= 13) = {stats.poisson.sf(12, lam):.6f}")

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# Limite superior: 10.0
# Horas fora do limite: [58 59 61]
# P(X >= 13) = 0.000274
