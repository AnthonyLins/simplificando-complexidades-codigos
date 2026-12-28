# Matemática da IA sem medo
# Capítulo 13 (Respostas comentadas), Exercício 15: versão corrigida
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
y = np.array([20, 35, 50])
y_prev = np.array([22, 30, 50])
mse = np.mean((y - y_prev) ** 2)
print(mse)    # 9.666666666666666
mae = np.mean(np.abs(y - y_prev))
print(mae)    # 2.3333333333333335
