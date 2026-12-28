# Matemática da IA sem medo
# Capítulo 12 (Exercícios), Exercício 15: este código TEM UM ERRO de propósito. Ache e corrija.
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
y = np.array([20, 35, 50])
y_prev = np.array([22, 30, 50])
mse = np.mean(y - y_prev) ** 2
print(mse)
