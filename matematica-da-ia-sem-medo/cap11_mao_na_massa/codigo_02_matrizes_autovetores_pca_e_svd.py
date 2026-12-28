# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.2 Matrizes, autovetores e PCA, Código 2 – Matrizes, autovetores, PCA e SVD (Capítulos 3 e 4)
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
# Camada densa z = Wx + b (Seção 3.6)
W = np.array([[0.5, -0.2, 0.3, 0.1], [-0.4, 0.6, 0.2, 0.0], [0.1, 0.1, -0.5, 0.7]])
b = np.array([0.1, -0.2, 0.05])
x = np.array([5, 1, 4, 2]) / 5
print(W @ x + b)
# Regressão do frete pelas equações normais (Seção 3.4)
peso = np.array([1, 2, 4, 5, 7.0])
frete = np.array([12.9, 13.5, 15.4, 15.9, 17.7])
Xd = np.column_stack([np.ones(5), peso])
beta = np.linalg.solve(Xd.T @ Xd, Xd.T @ frete)
print(beta.round(4))
# Autovalores e autovetores de A (Seção 4.1)
A = np.array([[2, 1], [1, 2.0]])
val, vec = np.linalg.eigh(A)
print(val, vec.round(3))
# PCA de horas e preço (Seções 4.2 a 4.4)
D = np.array([[2, 3], [4, 6], [5, 4], [7, 7], [8, 10], [10, 9.0]])
Dc = D - D.mean(axis=0)
S = Dc.T @ Dc / (len(D) - 1)
val, vec = np.linalg.eigh(S)
v1 = vec[:, 1] * np.sign(vec[0, 1])
print(S, val.round(3), v1.round(3))
print((Dc @ v1).round(2), (val[1] / val.sum()).round(3))
# SVD das notas (Seção 4.5)
R = np.array([[5, 4, 5, 1, 2], [4, 5, 4, 2, 1], [1, 2, 1, 5, 5], [3, 1, 2, 4, 5.0]])
U, s, Vt = np.linalg.svd(R, full_matrices=False)
print(s.round(2))
print(U[0, :2].round(3), Vt[:2, 0].round(3))   # dona Socorro e o vaso
print((U[:, :2] @ np.diag(s[:2]) @ Vt[:2]).round(1))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# [ 0.84 -0.32  0.05]
# [12.0167  0.8061]
# [1. 3.] [[-0.707  0.707]
#  [ 0.707  0.707]]
# [[8.4 7. ]
#  [7.  7.5]] [ 0.936 14.964] [0.729 0.684]
# [-5.31 -1.8  -2.44  1.07  3.85  4.63] 0.941
# [13.92  6.73  2.17  0.54]
# [0.556 0.474] [0.484 0.317]
# [[4.8 4.6 4.7 1.5 1.6]
#  [4.4 4.2 4.4 1.4 1.5]
#  [1.6 1.2 1.1 4.7 5.2]
#  [2.3 1.9 1.8 4.3 4.8]]
