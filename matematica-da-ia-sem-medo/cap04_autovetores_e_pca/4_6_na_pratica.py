# Matemática da IA sem medo
# Capítulo 4 (Autovetores e redução de dimensionalidade), Seção 4.6 Exemplo completo: o mapa do catálogo em duas dimensões, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import numpy as np
from sklearn.decomposition import PCA
X = np.array([[5,1,4,2],[2,3,4,1],[3,4,5,0],[4,5,2,5],[5,2,1,5],
              [5,1,2,5],[4,1,2,5],[1,5,5,0],[4,3,5,0],[3,2,3,4]])
pca = PCA(n_components=2)
Z = pca.fit_transform(X)              # centraliza e projeta
print(pca.explained_variance_ratio_.round(3))
# [0.762 0.173]
print(Z[0].round(2))    # vaso de barro
# [ 0.17 -2.36]
