# Matemática da IA sem medo
# Capítulo 9 (A matemática da IA generativa), Seção 9.6 Medindo e gerando: perplexidade e difusão, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import numpy as np
import torch
import torch.nn.functional as F
# 9.2: busca por cosseno
q = np.array([0.9, 0.1, 0.8])
P = np.array([[0.8, 0.1, 0.9], [0.3, 0.9, 0.7], [0.9, 0.3, 0.6], [0.1, 0.9, 0.1]])
cos = P @ q / (np.linalg.norm(P, axis=1) * np.linalg.norm(q))
print(cos.round(3), np.argsort(-cos)[:2])
# [0.993 0.646 0.973 0.236] [0 2]
# 9.4: atenção da frase "rede de dormir"
X = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
WQ = torch.tensor([[2., 0.], [0., 1.]])
WK = torch.tensor([[1., 0.], [1., 2.]])
Q, K, V = X @ WQ, X @ WK, X
A = F.softmax(Q @ K.T / 2 ** 0.5, dim=1)
print(A.numpy().round(3))
# [[0.164 0.164 0.673]
#  [0.108 0.446 0.446]
#  [0.045 0.187 0.768]]
print(F.scaled_dot_product_attention(Q, K, V).numpy().round(3))
# [[0.836 0.836]
#  [0.554 0.892]
#  [0.813 0.955]]
# 9.5: temperatura
z = torch.tensor([3.0, 2.2, 1.5, 0.8, 0.0])
for T in [0.5, 1.0, 1.5]:
    print(T, F.softmax(z / T, dim=0).numpy().round(3))
# 0.5 [0.79  0.159 0.039 0.01  0.002]
# 1.0 [0.546 0.245 0.122 0.06  0.027]
# 1.5 [0.431 0.253 0.159 0.099 0.058]
