# Matemática da IA sem medo
# Capítulo 5 (Derivadas e gradientes: medindo mudanças), Seção 5.6 Exemplo completo: frete, preço e faturamento, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import numpy as np
def F(p, f):
    return p * (200 - 2*p - 4*f)
h = 1e-4                                  # um passo bem pequeno
dFdp = (F(40 + h, 15) - F(40, 15)) / h
dFdf = (F(40, 15 + h) - F(40, 15)) / h
print(round(dFdp, 2), round(dFdf, 2))
# -20.0 -160.0

import torch
p = torch.tensor(40.0, requires_grad=True)
f = torch.tensor(15.0, requires_grad=True)
fat = p * (200 - 2*p - 4*f)
fat.backward()                            # calcula o gradiente
print(fat.item(), p.grad.item(), f.grad.item())
# 2400.0 -20.0 -160.0
