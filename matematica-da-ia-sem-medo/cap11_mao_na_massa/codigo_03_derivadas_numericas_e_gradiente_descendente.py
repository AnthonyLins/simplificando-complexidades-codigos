# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.3 Derivadas numéricas e gradiente descendente do zero, Código 3 – Derivadas numéricas e gradiente descendente (Capítulos 5 e 6)
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
# Derivada numérica de R(p) = p(60 - p) em p = 20 (Seção 5.1)
R = lambda p: p * (60 - p)
for h in [1, 0.1, 0.001]:
    print(h, round((R(20 + h) - R(20)) / h, 4), round((R(20 + h) - R(20 - h)) / (2 * h), 4))
# Gradiente numérico de F(p, f) em (40, 15) (Seção 5.6)
F = lambda p, f: p * (200 - 2 * p - 4 * f)
h = 1e-4
print(round((F(40 + h, 15) - F(40 - h, 15)) / (2 * h), 4),
      round((F(40, 15 + h) - F(40, 15 - h)) / (2 * h), 4))
# Gradiente descendente do zero para J'(w) = 38w - 30,76 (Seção 6.2)
def gd(eta, passos=4, w=0.0):
    caminho = [w]
    for _ in range(passos):
        w = w - eta * (38 * w - 30.76)
        caminho.append(w)
    return np.round(caminho, 4)
for eta in [0.005, 0.02, 0.05, 0.06]:
    print(eta, gd(eta))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# 1 19.0 20.0
# 0.1 19.9 20.0
# 0.001 19.999 20.0
# -20.0 -160.0
# 0.005 [0.     0.1538 0.2784 0.3793 0.461 ]
# 0.02 [0.     0.6152 0.7628 0.7983 0.8068]
# 0.05 [0.     1.538  0.1538 1.3996 0.2784]
# 0.06 [ 0.      1.8456 -0.5168  2.5071 -1.3634]
