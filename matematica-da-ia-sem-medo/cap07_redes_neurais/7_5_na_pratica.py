# Matemática da IA sem medo
# Capítulo 7 (Redes neurais por dentro), Seção 7.5 Grafos computacionais e diferenciação automática, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import torch
x = torch.tensor([2.0, 1.0]); y = torch.tensor(1.0)
W1 = torch.tensor([[0.5, -0.2], [-0.3, 0.8]], requires_grad=True)
b1 = torch.tensor([0.1, 0.0], requires_grad=True)
w2 = torch.tensor([1.0, -1.5], requires_grad=True)
b2 = torch.tensor(-0.2, requires_grad=True)
otim = torch.optim.SGD([W1, b1, w2, b2], lr=0.1)

def rede(x):
    h = torch.relu(W1 @ x + b1)          # camada oculta
    return torch.sigmoid(w2 @ h + b2)    # saída

erro = (rede(x) - y)**2
erro.backward()                          # retropropagação
print(round(erro.item(), 4), [[round(v, 4) for v in l] for l in W1.grad.tolist()])
# 0.1611 [[-0.3857, -0.1928], [0.5785, 0.2893]]
otim.step()                              # atualiza os pesos
print(round(rede(x).item(), 4), round(((rede(x) - y)**2).item(), 4))
# 0.6928 0.0944
