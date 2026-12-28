# Estatística sem medo
# Capítulo 11 (Mão na massa: Estatística com Python), Seção 11.4 Testes paramétricos e não-paramétricos
# Código do livro, de Anthony Lins. Errata e novidades: https://simplificandocomplexidades.com.br

from scipy import stats

sem_cdn = [2.8, 3.1, 2.6, 3.4, 2.9, 3.0, 3.3, 2.7, 3.2, 3.0]
com_cdn = [2.3, 2.5, 2.1, 2.6, 2.4, 2.2, 2.7, 2.4, 2.5, 2.3]

# Passo 1: checar pressupostos
print("Shapiro sem CDN p =",
      round(stats.shapiro(sem_cdn).pvalue, 3))
print("Shapiro com CDN p =",
      round(stats.shapiro(com_cdn).pvalue, 3))
print("Levene p =", round(stats.levene(sem_cdn, com_cdn).pvalue, 3))

# Passo 2: t de Welch (não exige variâncias iguais)
t = stats.ttest_ind(sem_cdn, com_cdn, equal_var=False)
print(f"t de Welch = {t.statistic:.2f} | p = {t.pvalue:.6f}")

# Não-paramétrico: Mann-Whitney
lay_a = [1.2, 1.5, 0.9, 2.1, 1.8, 1.1, 14.5, 1.4, 1.6, 9.8]
lay_b = [2.4, 3.1, 2.8, 2.2, 3.5, 2.9, 2.6, 3.3, 2.7, 3.0]
mw = stats.mannwhitneyu(lay_a, lay_b)
print("Mann-Whitney p =", round(mw.pvalue, 4))

# Pareados: mesmas 8 páginas antes e depois
antes  = [3.2, 4.1, 2.8, 3.9, 5.0, 3.5, 4.4, 3.0]
depois = [2.6, 3.2, 2.5, 3.1, 3.9, 3.0, 3.5, 2.7]
print("t pareado p =",
      round(stats.ttest_rel(antes, depois).pvalue, 5))
print("Wilcoxon  p =",
      round(stats.wilcoxon(antes, depois).pvalue, 4))

# 3 ou mais grupos: latência (ms) de 3 CDNs
a = [45, 52, 48, 50, 47, 55, 49, 51]
b = [53, 50, 58, 55, 52, 60, 54, 57]
c = [49, 51, 47, 53, 50, 52, 48, 54]
print("ANOVA p =", round(stats.f_oneway(a, b, c).pvalue, 4))
print("Kruskal-Wallis p =", round(stats.kruskal(a, b, c).pvalue, 4))
print(stats.tukey_hsd(a, b, c))   # quem difere de quem?

# Saída esperada (a última casa decimal pode variar com a versão das bibliotecas):
# Shapiro sem CDN p = 0.963
# Shapiro com CDN p = 0.982
# Levene p = 0.316
# t de Welch = 6.00 | p = 0.000018
# Mann-Whitney p = 0.0257
# t pareado p = 0.00035
# Wilcoxon  p = 0.0078
# ANOVA p = 0.0044
# Kruskal-Wallis p = 0.0126
# Pairwise Group Comparisons (95.0% Confidence Interval)
# Comparison  Statistic  p-value  Lower CI  Upper CI
#  (0 - 1)     -5.250     0.006    -9.008    -1.492
#  (0 - 2)     -0.875     0.829    -4.633     2.883
#  (1 - 0)      5.250     0.006     1.492     9.008
#  (1 - 2)      4.375     0.021     0.617     8.133
#  (2 - 0)      0.875     0.829    -2.883     4.633
#  (2 - 1)     -4.375     0.021    -8.133    -0.617
