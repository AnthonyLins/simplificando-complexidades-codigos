# Matemática da IA sem medo
# Capítulo 2 (Vetores: dados com tamanho e direção), Seção 2.6 Exemplo completo: "quem comprou isto também gosta de...", caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
X = np.array([[5,1,4,2],[2,3,4,1],[3,4,5,0],[4,5,2,5],[5,2,1,5]])
perfil = (X[0] + X[2]) / 2          # vaso + xilogravura
print(perfil)                         # [4.  2.5 4.5 1. ]
print(cosine_similarity([perfil], X).round(3))
# [[0.95  0.955 0.954 0.77  0.705]]
