# Matemática da IA sem medo
# Capítulo 6 (Otimização: aprender é descer a montanha), Seção 6.8 Exemplo completo: o computador aprende a reta inteira, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import numpy as np
x = np.array([1, 2, 4, 5, 7.0])
y = np.array([12.9, 13.5, 15.4, 15.9, 17.7])
b0, b1, eta = 0.0, 0.0, 0.02            # começa do zero
for passo in range(5000):
    erro = (b0 + b1*x) - y
    g0 = 2 * erro.mean()                # derivada em relação a b0
    g1 = 2 * (erro * x).mean()          # derivada em relação a b1
    b0, b1 = b0 - eta*g0, b1 - eta*g1
print(round(b0, 2), round(b1, 2))
# 12.02 0.81

import torch
xt, yt = torch.tensor(x).float(), torch.tensor(y).float()
w = torch.zeros(2, requires_grad=True)
otim = torch.optim.Adam([w], lr=0.1)
for passo in range(2000):
    otim.zero_grad()
    custo = ((w[0] + w[1]*xt - yt)**2).mean()
    custo.backward()                    # gradiente automático
    otim.step()                         # um passo do Adam
print([round(v, 2) for v in w.tolist()])
# [12.02, 0.81]
