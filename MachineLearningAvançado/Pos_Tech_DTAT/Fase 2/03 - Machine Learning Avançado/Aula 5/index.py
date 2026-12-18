# A validação cruzada (Cross-Validation) é uma técnica usada em Machine Learning para avaliar se um modelo consegue aprender bem e fazer previsões em dados que ainda não conhece.
# Como funciona?
# Em vez de dividir os dados apenas em treino e teste, dividimos os dados de treinamento em várias partes (folds).

# Por exemplo, na validação cruzada com 5 partes (K-Fold):
# 1. Os dados são divididos em 5 grupos.
# 2. O modelo treina com 4 grupos e valida com o grupo restante.
# 3. Esse processo se repete 5 vezes, alternando o grupo usado para validação.
# 4. No final, calculamos a média dos resultados das 5 avaliações.
# Exemplo
# Rodada	Dados para treino	Dados para validação
# 1	Grupos 2, 3, 4 e 5	Grupo 1
# 2	Grupos 1, 3, 4 e 5	Grupo 2
# 3	Grupos 1, 2, 4 e 5	Grupo 3
# 4	Grupos 1, 2, 3 e 5	Grupo 4
# 5	Grupos 1, 2, 3 e 4	Grupo 5


# Qual a vantagem?

# O resultado não depende de uma única divisão dos dados. Assim, temos uma avaliação mais confiável de como o modelo pode se comportar diante de dados novos.

# Resumindo: a validação cruzada permite testar o modelo várias vezes, usando diferentes partes dos dados para validação, e depois calcular a média do desempenho.

# Desvantagem: A principal desvantagem da validação cruzada é justamente o maior custo computacional e o tempo de processamento.