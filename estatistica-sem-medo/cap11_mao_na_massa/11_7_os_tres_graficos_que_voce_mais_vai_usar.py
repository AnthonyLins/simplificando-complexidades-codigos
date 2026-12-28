# Estatística sem medo
# Capítulo 11 (Mão na massa: Estatística com Python), Seção 11.7 Os três gráficos que você mais vai usar
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset("tips")  # dados de exemplo do seaborn

fig, axs = plt.subplots(1, 3, figsize=(14, 4))
# distribuição
sns.histplot(df["total_bill"], kde=True, ax=axs[0])
# comparação entre grupos
sns.boxplot(data=df, x="day", y="total_bill", ax=axs[1])
# correlações
corr = df.select_dtypes("number").corr()
sns.heatmap(corr, annot=True, cmap="RdBu",
            vmin=-1, vmax=1, ax=axs[2])
plt.tight_layout()
plt.show()
