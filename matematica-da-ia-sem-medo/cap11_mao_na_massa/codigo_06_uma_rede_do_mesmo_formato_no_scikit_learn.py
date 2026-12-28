# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.4 A rede 2-2-1 do Capítulo 7 em NumPy, PyTorch e scikit-learn, Código 6 – Uma rede do mesmo formato no scikit-learn
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
from sklearn.neural_network import MLPClassifier
# Visitas e favoritos de oito clientes; 1 = comprou
X = np.array([[2, 1], [0, 0], [3, 2], [1, 0], [4, 1], [0, 1], [3, 0], [1, 2]])
y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
rede = MLPClassifier(hidden_layer_sizes=(2,), activation="relu",
                     solver="lbfgs", random_state=0, max_iter=1000, alpha=1.0)
rede.fit(X, y)
print([w.shape for w in rede.coefs_], [b.shape for b in rede.intercepts_])
print(rede.predict_proba([[2, 1]]).round(3))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# [(2, 2), (2, 1)] [(2,), (1,)]
# [[0.377 0.623]]
