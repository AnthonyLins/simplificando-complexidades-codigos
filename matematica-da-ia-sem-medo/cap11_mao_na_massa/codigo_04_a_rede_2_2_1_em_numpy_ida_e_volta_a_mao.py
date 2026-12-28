# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.4 A rede 2-2-1 do Capítulo 7 em NumPy, PyTorch e scikit-learn, Código 4 – A rede 2-2-1 em NumPy, ida e volta à mão (Capítulo 7)
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
sig = lambda z: 1 / (1 + np.exp(-z))
x = np.array([2.0, 1.0]); y = 1.0
W1 = np.array([[0.5, -0.2], [-0.3, 0.8]]); b1 = np.array([0.1, 0.0])
v = np.array([1.0, -1.5]); c = -0.2
# Ida (Seção 7.3)
z1 = W1 @ x + b1; h = np.maximum(z1, 0)
z2 = v @ h + c; yh = sig(z2); E = (yh - y) ** 2
print(z1, round(z2, 4), round(yh, 4), round(E, 4))
# Volta (Seção 7.4)
d2 = 2 * (yh - y) * yh * (1 - yh)
gv, gc = d2 * h, d2
d1 = d2 * v * (z1 > 0)
gW1, gb1 = np.outer(d1, x), d1
print(round(d2, 4), gv.round(4), gW1.round(4))
# Atualização com eta = 0,1 (Seção 7.7)
eta = 0.1
W1, b1 = W1 - eta * gW1, b1 - eta * gb1
v, c = v - eta * gv, c - eta * gc
yh2 = sig(v @ np.maximum(W1 @ x + b1, 0) + c)
print(round(yh2, 4), round((yh2 - y) ** 2, 4))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# [0.9 0.2] 0.4 0.5987 0.1611
# -0.1928 [-0.1736 -0.0386] [[-0.3857 -0.1928]
#  [ 0.5785  0.2893]]
# 0.6928 0.0944
