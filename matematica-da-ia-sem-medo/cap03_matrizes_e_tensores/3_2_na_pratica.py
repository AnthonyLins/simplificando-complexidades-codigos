# Matemática da IA sem medo
# Capítulo 3 (Matrizes e tensores: tabelas que transformam), Seção 3.2 Multiplicação matriz-vetor e matriz-matriz, passo a passo, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import numpy as np
X = np.array([[5,1,4,2],[2,3,4,1],[3,4,5,0],[4,5,2,5],[5,2,1,5]])
C = np.array([[1,0,1,0,0],[0,1,0,1,0],[0,0,0,1,1],[1,0,0,0,1]])
w = np.array([0.5, 0.3, 1.0, 0.2])
print(X @ w)              # [7.2 6.1 7.7 6.5 5.1]
print((C @ X).shape)      # (4, 4)
print((C @ X)[0] / 2)     # [4.  2.5 4.5 1. ]
