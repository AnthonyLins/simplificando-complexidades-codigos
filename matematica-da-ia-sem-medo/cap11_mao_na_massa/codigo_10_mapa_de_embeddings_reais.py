# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.6 Os gráficos que mais ajudam a ver a matemática, Código 10 – Mapa de embeddings reais (Capítulos 4 e 9)
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

# Este código continua o Código 9 no livro; as linhas abaixo vêm de lá,
# para que ele rode sozinho.
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["axes.formatter.use_locale"] = False
AZUL, VERDE, LARANJA = "#1F3A5F", "#2A9D8F", "#E76F51"
virg = plt.FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))

# 3) e 4) Mapa e similaridades de embeddings reais (Capítulo 9)
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
fichas = {"renda": "Renda de bilro artesanal para decorar a mesa",
          "panô": "Panô bordado à mão para enfeitar a parede",
          "vaso": "Vaso de barro pintado para decorar a sala",
          "xilogravura": "Xilogravura de cordel para pendurar na parede",
          "rede": "Rede de dormir de algodão para a varanda",
          "garrafa": "Garrafa térmica que mantém o café quente",
          "bolsa": "Bolsa de palha resistente para a feira",
          "cesto": "Cesto de cipó para guardar roupas"}
modelo = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
E = modelo.encode(list(fichas.values()), normalize_embeddings=True)
P = PCA(n_components=2).fit_transform(E)
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(P[:4, 0], P[:4, 1], color=AZUL, label="decoração")
ax.scatter(P[4:, 0], P[4:, 1], color=VERDE, label="utilidade")
for nome, (a, b) in zip(fichas, P):
    desloc = (-28, -12) if nome == "cesto" else (5, 4)
    ax.annotate(nome, (a, b), textcoords="offset points", xytext=desloc, fontsize=8)
ax.set_xlabel("componente 1"); ax.set_ylabel("componente 2"); ax.legend(frameon=False, fontsize=8)
ax.xaxis.set_major_formatter(virg); ax.yaxis.set_major_formatter(virg)
fig.tight_layout(); fig.savefig("fig73_mapa_embeddings.png", dpi=200); plt.close()
S = E @ E.T
fig, ax = plt.subplots(figsize=(5.6, 4.4))
im = ax.imshow(S, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(8), fichas, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(8), fichas, fontsize=8)
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{S[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=7,
                color="white" if S[i, j] > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.8, format=virg)
fig.tight_layout(); fig.savefig("fig74_similaridade.png", dpi=200); plt.close()
print(S.round(2))
