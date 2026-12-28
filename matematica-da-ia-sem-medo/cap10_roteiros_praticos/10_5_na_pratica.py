# Matemática da IA sem medo
# Capítulo 10 (Roteiros práticos para projetos), Seção 10.5 Como explicar a matemática de um modelo para quem não é da área, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
# 10.1: padronização (o scikit-learn divide por n, como no texto)
X = np.array([[35, 4.2], [120, 4.8], [80, 3.9], [245, 4.5]])
Z = StandardScaler().fit_transform(X)
print(Z.round(3))
# [[-1.087 -0.447]
#  [ 0.     1.342]
#  [-0.512 -1.342]
#  [ 1.599  0.447]]
print(np.linalg.norm(Z[1] - Z[0]).round(2), np.linalg.norm(Z[1] - Z[3]).round(2))
# 2.09 1.83
# 10.4: softmax ingênua x estável
z = np.array([1000.0, 999.0, 998.0])
with np.errstate(over="ignore", invalid="ignore"):
    print(np.exp(z) / np.exp(z).sum())
# [nan nan nan]
print((np.exp(z - z.max()) / np.exp(z - z.max()).sum()).round(3))
# [0.665 0.245 0.09 ]
print(torch.log_softmax(torch.tensor(z), dim=0).numpy().round(3))
# [-0.408 -1.408 -2.408]
