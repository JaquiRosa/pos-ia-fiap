import pandas as pd # Manipulação de dados
import matplotlib.pyplot as plt # Plota gráficos

from sklearn.model_selection import train_test_split # Separa os dados em train e test
from sklearn.linear_model import LinearRegression # Regressão Linear
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score #Métricas de avaliação do modelo para avaliação do modelo


# Importando a base de dados
dados = pd.read_excel("Sorvete.xlsx")
print(dados.head())

# Visualizando os dados
plt.scatter(dados['Temperatura'], dados['Vendas_Sorvetes']) #gráfico de dispersão, mostra pares de valores como pontos.
plt.xlabel('Temperatura (°C)')
plt.ylabel('Vendas de Sorvetes (milhares)')
plt.title('Relação entre Temperatura e Vendas de Sorvetes')
print(plt.show())

#CORRELAÇÃO: +1 indica que as variáveis aumentam juntas de forma perfeita, 
# 0 indica que não há uma relação linear clara 
# −1 indica que, quando uma aumenta, a outra diminui de forma perfeita.

print(dados.corr()) # Calcula a correlação entre as variáveis do DataFrame
print("A correlação entre Temperatura e Vendas de Sorvetes é:", dados['Temperatura'].corr(dados['Vendas_Sorvetes']))


# Dividindo os dados em conjuntos de treinamento e teste
X = dados[['Temperatura']]  # Recurso (variável independente)
y = dados['Vendas_Sorvetes']  # Rótulo (variável dependente)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) #test_size=0.2, 80% treino e 20% teste, random_state=42 deve ser sempre o mesmo para garantir a reprodutibilidade dos resultados

print(X_train.shape, X_test.shape)
print('Mostra o tamanho do conjunto de treinamento e teste, sendo linha e coluna respectivamente.')


# Criando e treinando o modelo de regressão linear
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# Fazendo previsões no conjunto de teste
previsoes = modelo.predict(X_test) #predict é os 20% de teste, ou seja, o modelo vai prever as vendas de sorvete com base na temperatura.

y_train.plot(kind="hist", bins=10, title="Distribuição das vendas de sorvete")
plt.xlabel("Vendas de sorvete")
plt.ylabel("Frequência")
plt.show()

# Avaliando o desempenho do modelo
erro_medio_quadratico = mean_squared_error(y_test, previsoes)
erro_absoluto_medio = mean_absolute_error(y_test, previsoes)
r_quadrado = r2_score(y_test, previsoes)

print(f'Erro Médio Quadrático: {erro_medio_quadratico}')
print(f'Erro Absoluto Médio: {erro_absoluto_medio}')
print(f'R² (coeficiente de determinação): {r_quadrado}')

# Visualizando as previsões
plt.scatter(X_test, y_test, label='Real')
plt.scatter(X_test, previsoes, label='Previsto', color='red')
plt.xlabel('Temperatura (°C)')
plt.ylabel('Vendas de Sorvetes (milhares)')
plt.title('Previsões do Modelo de Regressão Linear')
plt.legend()
print(plt.show())

#Quanto mais proximo de 1 o R², melhor o modelo se ajusta aos dados.