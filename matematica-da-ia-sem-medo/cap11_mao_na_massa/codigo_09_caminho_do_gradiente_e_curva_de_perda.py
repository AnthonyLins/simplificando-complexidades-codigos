# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.6 Os gráficos que mais ajudam a ver a matemática, Código 9 – Caminho do gradiente e curva de perda (Capítulos 6 e 7)
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["axes.formatter.use_locale"] = False
AZUL, VERDE, LARANJA = "#1F3A5F", "#2A9D8F", "#E76F51"
virg = plt.FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
# 1) Caminho do gradiente descendente sobre o custo (Capítulo 6)
x = np.array([1, 2, 4, 5, 7.0]); r = np.array([12.9, 13.5, 15.4, 15.9, 17.7]) - 12
J = lambda w: ((r - w * x) ** 2).mean()
ws = np.linspace(-0.1, 1.7, 200)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(ws, [J(w) for w in ws], color="gray")
for eta, cor in [(0.02, VERDE), (0.05, LARANJA)]:
    w, cam = 0.0, [0.0]
    for _ in range(5):
        w = w - eta * (38 * w - 30.76); cam.append(w)
    ax.plot(cam, [J(w) for w in cam], "o-", color=cor, ms=4, label=f"η = {eta}".replace(".", ","))
ax.set_xlabel("w"); ax.set_ylabel("custo J(w)"); ax.legend(frameon=False)
ax.xaxis.set_major_formatter(virg); ax.yaxis.set_major_formatter(virg)
fig.tight_layout(); fig.savefig("fig71_caminho_gd.png", dpi=200); plt.close()
# 2) Curva de perda da rede 2-2-1 da Lia (Capítulo 7)
import torch
torch.manual_seed(0)
xt = torch.tensor([2.0, 1.0])
W1 = torch.tensor([[0.5, -0.2], [-0.3, 0.8]], requires_grad=True)
b1 = torch.tensor([0.1, 0.0], requires_grad=True)
v = torch.tensor([1.0, -1.5], requires_grad=True)
c = torch.tensor(-0.2, requires_grad=True)
otim = torch.optim.SGD([W1, b1, v, c], lr=0.1)
perdas = []
for passo in range(30):
    otim.zero_grad()
    E = (torch.sigmoid(v @ torch.relu(W1 @ xt + b1) + c) - 1) ** 2
    perdas.append(E.item()); E.backward(); otim.step()
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(range(1, 31), perdas, "o-", color=AZUL, ms=3)
ax.set_xlabel("passo do treino"); ax.set_ylabel("erro E"); ax.yaxis.set_major_formatter(virg)
fig.tight_layout(); fig.savefig("fig72_perda_rede.png", dpi=200); plt.close()
print([round(p, 3) for p in perdas[:3]], round(perdas[-1], 4))
