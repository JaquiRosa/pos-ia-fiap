import pandas as pd
dados = pd.read_excel('Base de Dados/Recrutamento.xlsx')
print(dados.shape)
pd.set_option('display.max_columns', None)
print(dados.head())
print(set(dados.status))
print(dados.describe())

import missingno as msno #utilizada para visualizar dados ausentes (valores nulos) em um dataset
import matplotlib.pyplot as plt

msno.matrix(dados)
plt.show(block=False) #visualizar graficamente onde existem valores null
plt.pause(0.5)
plt.close()

print(dados.isnull().sum()) #visualizar os nulos na tabela
print('67 valores nulos em salário')

import seaborn as sb
sb.boxplot(x="status", y="salary", data=dados, palette="hls")
plt.show(block=False)
plt.pause(0.5)
plt.close()

dados["salary"] = dados["salary"].fillna(0) #fillna = preencha os nulos 
print(dados.isnull().sum())

sb.boxplot(x=dados["hsc_p"])
plt.show(block=False)
plt.pause(0.5)
plt.close()

sb.histplot(data=dados, x="hsc_p")
plt.show(block=False)
plt.pause(0.5)
plt.close()

sb.boxplot(x=dados["degree_p"])
plt.show(block=False)
plt.pause(0.5)
plt.close()

sb.histplot(data=dados, x="degree_p")
plt.show(block=False) 
plt.pause(0.5)
plt.close()

sb.set_theme(style='whitegrid', palette = 'muted')
ax=sb.swarmplot(data=dados, x='mba_p', y='status', hue='workex') #hue é o parâmetro do Seaborn utilizado para separar os dados por cores de acordo com uma terceira variável.
ax.set(xlabel='mba_p')
ax.set(ylabel='status')
plt.show(block=False)
plt.pause(0.5)
plt.close()

import plotly.express as px

fig=px.violin(dados, y='salary', x='specialisation', color='gender', box=True, points='all')
fig.show()

correlation_matrix = dados.corr(numeric_only=True).round(2)

fig, ax = plt.subplots(figsize=(8,8))    
sb.heatmap(data=correlation_matrix, annot=True, linewidths=.5, ax=ax)
plt.show(block=False)
plt.pause(0.5)
plt.close()#Antes não aparecia variáveis do tipo texto como gênero e dummy

from sklearn.preprocessing import LabelEncoder
print(dados.head())


colunas=['gender','workex','specialisation','status']

label_encoder = LabelEncoder()
for col in colunas:
    dados[col] = label_encoder.fit_transform(dados[col])
print(dados.head()) #transforma texto em número 

dummy_hsc_s=pd.get_dummies(dados['hsc_s'], prefix='dummy')
dummy_degree_t=pd.get_dummies(dados['degree_t'], prefix='dummy') #Transforma categorias em colunas separadas, usando valores binários (True/False ou 1/0).

dados_dummy = pd.concat([dados,dummy_hsc_s,dummy_degree_t],axis=1) 
dados_dummy.drop(['hsc_s','degree_t','salary'],axis=1, inplace=True)
print(dados_dummy.head()) #Junta as novas colunas criadas ao dataset original.
#Observe que aumentaram a quantidade de colunas


correlation_matrix = dados_dummy.corr(numeric_only=True).round(2)

fig, ax = plt.subplots(figsize=(12,12))    
sb.heatmap(data=correlation_matrix, annot=True, linewidths=.5, ax=ax)
plt.show(block=False)
plt.pause(0.5)
plt.close() #Agora aparece variáveis do tipo texto como gênero e dummy

x = dados_dummy[['ssc_p', 'hsc_p', 'degree_p', 'workex', 'mba_p']]
y = dados_dummy['status']

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier #KNN

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, stratify=y, random_state=42)
print(x_train.shape)
print(x_test.shape)

#padronizando e normalizando as colunas na mesma escala

from sklearn.preprocessing import StandardScaler, MinMaxScaler

#padronização
scaler = StandardScaler()
scaler.fit(x_train)
x_train_escalonado = scaler.transform(x_train)
x_test_escalonado = scaler.transform(x_test)
print(x_train_escalonado)
print(x_test_escalonado)

import numpy as np

error = []

for i in range(1,10):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(x_train_escalonado, y_train)
    pred_i = knn.predict(x_test_escalonado)
    error.append(np.mean(pred_i != y_test))

plt.figure(figsize=(12,6))
plt.plot(range(1,10), error, color='red', linestyle='dashed', marker='o', markerfacecolor='blue', markersize=10)
plt.title('Erro médio para K')
plt.xlabel('Valor de K')
plt.ylabel('Erro Médio')
plt.show()
plt.pause(0.5)
plt.close()
 #gráfico para descobrir o valor de K que tem menor erro médio, neste caso seria 5 ou 6. Nunca considerar o 1

#1. KNeighborsClassifier(): cria o modelo KNN.
#2. fit(): fornece os dados para o modelo aprender.
#3. x_train_escalonado: contém as características dos candidatos (notas, experiência etc.).
#4. y_train: contém as respostas corretas, ou seja, se os candidatos conseguiram colocação ou não.


##### MODELO KNN #####
modelo_classificador = KNeighborsClassifier(n_neighbors=5)#Escolhemos o K=5
modelo_classificador.fit(x_train_escalonado, y_train)
y_predito = modelo_classificador.predict(x_test_escalonado)
print(y_predito) #resultado das previsões (1 1 1 1 1 0 1 1 0 1....)

from sklearn.metrics import accuracy_score #mede a acurácia do modelo 

print(accuracy_score(y_test, y_predito)) # y_test é 20% dos dados separados que contém o gabarito e o y_predito é o que o modelo previu.
print('A acurácia do modelo KNN com random-state=42 foi de 0.8604651162790697, já com random-state = 7 foi 0.88372093023...,' )
print('ou seja, o ideal é fazer um Cross Validation, onde vc divide em uns 5 grupos de treinos e testes, e faz a média com todos as 5 acurácias')


##### MODELO SVM #####
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
svm= Pipeline(
    [
        ('linear_svc', LinearSVC(C=1))
    ]
)

svm.fit(x_train_escalonado, y_train)
y_predito_svm=svm.predict(x_test_escalonado)
print(accuracy_score(y_test, y_predito_svm))
print('A acurácia do modelo SVM foi o mesmo do KNN, mas foi uma coincidência,')
print(f'no random-state=7 o modelo KNN foi de 88% e o SVM foi de 86%')