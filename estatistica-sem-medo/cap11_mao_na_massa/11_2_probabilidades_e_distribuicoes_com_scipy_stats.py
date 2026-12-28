# Estatística sem medo
# Capítulo 11 (Mão na massa: Estatística com Python), Seção 11.2 Probabilidades e distribuições com scipy.stats
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

from scipy import stats

# Binomial: 20 visitantes, conversão de 5%
binom = stats.binom(n=20, p=0.05)
print(f"P(ninguém compra)    = {binom.pmf(0):.4f}")
print(f"P(3 ou mais compram) = {binom.sf(2):.4f}")  # P(X > 2)

# Poisson: média de 4 erros 500 por hora
pois = stats.poisson(mu=4)
print(f"P(0 erros)           = {pois.pmf(0):.4f}")
print(f"P(8 ou mais erros)   = {pois.sf(7):.4f}")

# Normal: carregamento ~ N(2,0 ; 0,4)
norm = stats.norm(loc=2.0, scale=0.4)
print(f"P(X > 2,8 s)         = {norm.sf(2.8):.4f}")
print(f"p95 teórico          = {norm.ppf(0.95):.3f} s")

# Bayes: alerta de fraude
p_f, sens, fp = 0.01, 0.95, 0.05
p_alerta = sens * p_f + fp * (1 - p_f)
print(f"P(fraude | alerta)   = {sens * p_f / p_alerta:.3f}")

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# P(ninguém compra)    = 0.3585
# P(3 ou mais compram) = 0.0755
# P(0 erros)           = 0.0183
# P(8 ou mais erros)   = 0.0511
# P(X > 2,8 s)         = 0.0228
# p95 teórico          = 2.658 s
# P(fraude | alerta)   = 0.161
