# Matemática da IA sem medo
# Capítulo 11 (Mão na massa), Seção 11.5 Softmax, entropia cruzada e atenção; embeddings com Hugging Face, Código 8 – Tokenização e busca semântica com um modelo real
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

from sentence_transformers import SentenceTransformer
modelo = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
print(modelo.tokenizer.tokenize("Renda de bilro linda!"))
fichas = ["Renda de bilro artesanal para decorar a mesa",
          "Rede de dormir de algodão para a varanda",
          "Panô bordado à mão para enfeitar a parede",
          "Garrafa térmica que mantém o café quente"]
E = modelo.encode(fichas, normalize_embeddings=True)
q = modelo.encode(["presente decorativo artesanal"], normalize_embeddings=True)
print(E.shape)
notas = (E @ q.T).ravel()          # vetores com norma 1: cosseno = produto escalar
for i in notas.argsort()[::-1]:
    print(f"{notas[i]:.3f}  {fichas[i]}")

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# ['▁Rend', 'a', '▁de', '▁bil', 'ro', '▁linda', '!']
# (4, 384)
# 0.771  Renda de bilro artesanal para decorar a mesa
# 0.589  Panô bordado à mão para enfeitar a parede
# 0.327  Rede de dormir de algodão para a varanda
# 0.291  Garrafa térmica que mantém o café quente
