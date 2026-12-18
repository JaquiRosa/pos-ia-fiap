import pandas as pd
dados = pd.read_excel('gaf_esp.xlsx')
print(dados.head())
print(dados.tail()) #últimos dados da tabela

print(dados.describe()) #estatísticas descritivas
print(dados.shape)#número de linhas e colunas

import pandas as pd

pd.set_option('display.max_columns', None)
print(dados.groupby('Espécie').describe())

import matplotlib.pyplot as plt
dados.plot.scatter(x = 'Comprimento do Abdômen', y = 'Comprimento das Antenas')
plt.show()

from sklearn import * #importanto tudo do sklearn
from sklearn.model_selection import train_test_split

x = dados[['Comprimento do Abdômen', 'Comprimento das Antenas']] #Quando coloca mais de uma variável adiciona-se um [], pq é uma lista dentro de outra lista. 
print(x)

y = dados['Espécie']
print(y) #Target

#Separando dados de treino e teste
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, stratify=y, random_state=42)
 #20% de dados para teste e 80% para treino. 
 # Stratify garante proporção entre a divisão dos dados para treino e teste entre variáveis quando se tem dados com composições diferentes. 
 #random_state = semente aleatória

print(f'{list(y_train).count('Gafanhoto')} gafanhotos')
print(f'{list(y_train).count('Esperança')} esperanças')
print('Se não tivesse colocado o stratify, o Gafanhoto seriam 38 e Esperança 42, mas com stratify ambos são 40')

print(f'{len(x_train)} dados para treino')
print(f'{len(x_test)} dados para teste')

#Usando o método KNN
from sklearn.neighbors import KNeighborsClassifier

modelo_classificador = KNeighborsClassifier(n_neighbors=3)

#Treinando o modelo com .fit
modelo_classificador.fit(x_train, y_train)
print(modelo_classificador.predict([[8,6]])) #8 e 6 é só um teste de comprimento do abdômen(8) e antena(6) para ver o que vai prever
print('Ele chutou esperança, então o modelo acertou a previsão')

y_predito = modelo_classificador.predict(x_test) #armazena as previsões que o modelo fez para todos os registros do conjunto de teste (x_test).

from sklearn.metrics import accuracy_score
print(f'{accuracy_score(y_true = y_test, y_pred= y_predito)} ou seja, 100% de acurácia')
