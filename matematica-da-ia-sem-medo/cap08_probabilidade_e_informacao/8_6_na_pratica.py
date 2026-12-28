# Matemática da IA sem medo
# Capítulo 8 (Probabilidade e informação nos modelos), Seção 8.6 Exemplo completo: o classificador de avaliações da MangueShop, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import torch
import torch.nn.functional as F
# 8.1 e 8.4: softmax e entropia cruzada (classe correta: negativa, índice 0)
z = torch.tensor([[2.0, 1.0, 0.1]])
print(F.softmax(z, dim=1).numpy().round(3))
# [[0.659 0.242 0.099]]
print(round(F.cross_entropy(z, torch.tensor([0])).item(), 3))
# 0.417
# 8.6: log-loss das quatro avaliações com w = (1; -1) e b = 0
X = torch.tensor([[2., 0.], [0., 2.], [1., 1.], [0., 1.]])
y = torch.tensor([1., 0., 1., 0.])
w = torch.tensor([1.0, -1.0], requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
perda = F.binary_cross_entropy_with_logits(X @ w + b, y)
perda.backward()
print(round(perda.item(), 4), w.grad.numpy().round(4), round(b.grad.item(), 4))
# 0.3151 [-0.1846  0.0018] -0.0578
