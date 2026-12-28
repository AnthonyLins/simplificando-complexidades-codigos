# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.5 Softmax, entropia cruzada e atenção; embeddings com Hugging Face, Código 7 – Softmax, entropia cruzada e atenção (Capítulos 8 e 9)
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))   # truque do máximo
    return e / e.sum(axis=-1, keepdims=True)
# Softmax e entropia cruzada (Seções 8.1 e 8.4)
z = np.array([2.0, 1.0, 0.1])
q = softmax(z)
print(q.round(3), round(-np.log(q[0]), 3))
# Atenção (Seção 9.4)
def atencao(Q, K, V):
    d = Q.shape[-1]
    A = softmax(Q @ K.T / np.sqrt(d))
    return A, A @ V
X = np.array([[1, 0], [0, 1], [1, 1.0]])
WQ = np.array([[2, 0], [0, 1.0]]); WK = np.array([[1, 0], [1, 2.0]])
A, saida = atencao(X @ WQ, X @ WK, X)
print(A.round(3)); print(saida.round(3))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# [0.659 0.242 0.099] 0.417
# [[0.164 0.164 0.673]
#  [0.108 0.446 0.446]
#  [0.045 0.187 0.768]]
# [[0.836 0.836]
#  [0.554 0.892]
#  [0.813 0.955]]
