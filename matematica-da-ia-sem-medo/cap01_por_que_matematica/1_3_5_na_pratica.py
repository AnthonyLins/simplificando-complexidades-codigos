# Matemática da IA sem medo
# Capítulo 1 (Por que a IA precisa de matemática?), Seção 1.3.5 Somatório e produtório, caixa NA PRÁTICA
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br
# As saídas esperadas estão nos comentários ao lado de cada print.

import numpy as np
precos = np.array([89, 145, 60])
qtd = np.array([4, 2, 5])
print(np.sum(precos * qtd))     # 946
probs = np.array([0.2, 0.1, 0.05])
print(np.prod(probs))            # 0.0010000000000000002
print(np.sum(np.log10(probs)))   # -3.0
