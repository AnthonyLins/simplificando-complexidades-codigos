# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.1 Vetores, normas e cosseno com NumPy, Código 1 – Normas, distâncias e cosseno (Capítulo 2)
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
import pandas as pd
nomes = ["Vaso", "Renda", "Xilogravura", "Rede", "Bolsa"]
X = np.array([[5, 1, 4, 2], [2, 3, 4, 1], [3, 4, 5, 0],
              [4, 5, 2, 5], [5, 2, 1, 5]], dtype=float)
# Normas L1 e L2 de cada produto (Tabela 10)
L1 = np.abs(X).sum(axis=1)
L2 = np.sqrt((X ** 2).sum(axis=1))
print(L1, L2.round(2))
# Distância euclidiana do vaso aos outros (Tabela 11)
print(np.linalg.norm(X - X[0], axis=1).round(2))
# Cosseno entre o vaso e todos (Tabela 13)
cos = X @ X[0] / (L2 * L2[0])
print(pd.Series(cos, index=nomes).round(3).sort_values(ascending=False))
# Perfil de dona Socorro: média do vaso e da xilogravura (Tabela 14)
perfil = (X[0] + X[2]) / 2
cos_p = X @ perfil / (L2 * np.linalg.norm(perfil))
print(perfil, cos_p.round(3))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# [12. 10. 12. 16. 13.] [6.78 5.48 7.07 8.37 7.42]
# [0.   3.74 4.24 5.48 4.36]
# Vaso           1.000
# Renda          0.834
# Bolsa          0.815
# Xilogravura    0.813
# Rede           0.758
# dtype: float64
# [4.  2.5 4.5 1. ] [0.95  0.955 0.954 0.77  0.705]
