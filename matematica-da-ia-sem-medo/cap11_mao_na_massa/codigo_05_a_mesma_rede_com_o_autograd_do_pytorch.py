# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.4 A rede 2-2-1 do Capítulo 7 em NumPy, PyTorch e scikit-learn, Código 5 – A mesma rede com o autograd do PyTorch
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import torch
x = torch.tensor([2.0, 1.0]); y = torch.tensor(1.0)
W1 = torch.tensor([[0.5, -0.2], [-0.3, 0.8]], requires_grad=True)
b1 = torch.tensor([0.1, 0.0], requires_grad=True)
v = torch.tensor([1.0, -1.5], requires_grad=True)
c = torch.tensor(-0.2, requires_grad=True)
yh = torch.sigmoid(v @ torch.relu(W1 @ x + b1) + c)
E = (yh - y) ** 2
E.backward()
print(W1.grad.numpy().round(4), v.grad.numpy().round(4), round(c.grad.item(), 4))

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# [[-0.3857 -0.1928]
#  [ 0.5785  0.2893]] [-0.1736 -0.0386] -0.1928
