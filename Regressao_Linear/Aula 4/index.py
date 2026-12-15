import pandas as pd

df = pd.read_csv("Churn_Modelling.csv", sep=";")
print(df.head())

print(df.shape)

import matplotlib.pyplot as plt

# Criar o gráfico de boxplot
# Obs: os circulos no gráfico são os outliers, ou seja, estão fora do padrão
plt.boxplot(df['CreditScore'])
plt.title('CreditScore')
plt.ylabel('Valores')
plt.show()

print(f'{df['CreditScore'].min()} crédito mínimo')
print(f'{df['CreditScore'].max()} crédito máximo')

# Criar o gráfico de boxplot
plt.boxplot(df['Age'])
plt.title('Age')
plt.ylabel('Valores')
plt.show()

print(f'{df['Age'].min()} idade mínima')
print(f'{df['Age'].max()} idade máxima')

# Criar o gráfico de boxplot
plt.boxplot(df['Tenure'])
plt.title('Tenure')
plt.ylabel('Valores')
plt.show()

print(f'{df['Tenure'].min()} tempo de permanência mínima')
print(f'{df['Tenure'].max()} tempo de permanência máxima')

# Criar o gráfico de boxplot
plt.boxplot(df['Balance'])
plt.title('Balance')
plt.ylabel('Valores')
plt.show()

print(f'{df['Balance'].min()} saldo mínimo')
print(f'{df['Balance'].max()} saldo máximo')

# Criar o gráfico de boxplot
plt.boxplot(df['NumOfProducts'])
plt.title('NumOfProducts')
plt.ylabel('Valores')
plt.show()

print(f'{df['NumOfProducts'].min()} produtos mínimos')
print(f'{df['NumOfProducts'].max()} produtos máximos')

# Criar o gráfico de boxplot
plt.boxplot(df['EstimatedSalary'])
plt.title('EstimatedSalary')
plt.ylabel('Valores')
plt.show()

print(f'{df['EstimatedSalary'].min()} salário estimado mínimo')
print(f'{df['EstimatedSalary'].max()} salário estimado máximo')

print(df.head())
print('tabela com strings')

from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

label_encoder = LabelEncoder()

# Ajustar e transformar os rótulos de string para valores numéricos
df['Surname'] = label_encoder.fit_transform(df['Surname'])
df['Geography'] = label_encoder.fit_transform(df['Geography'])
df['Gender'] = label_encoder.fit_transform(df['Gender'])


print(df.head())
print('tabela sem strings')

#transformando dados em treino e teste

from sklearn.model_selection import train_test_split

X = df.drop(columns=['Exited']) # Variáveis características, todas menos Exited.
y = df['Exited'] # O que eu quero prever. (Target) 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Fórmula de Normalização: xScaled = (x - min(x)) / (max(x) - min(x))
# x = varável da coluna (Target), a escala será de 0 a 1. 
# A classe utilizada no sklearn é MinMaxScaler, que faz a normalização de forma automática.

scaler = MinMaxScaler() #chamando o metodo de normalização dos dados (0-1)

scaler.fit(X_train)

x_train_min_max_scaled = scaler.transform(X_train)
x_test_min_max_scaled= scaler.transform(X_test)
print(x_train_min_max_scaled)
print('Idades normalizadas')

#Fórmula de Padronização: Z = (x - média(x)) / desvio padrão(x)
# É mais sensível a outliers, mas é mais robusta que a normalização. A escala será de -3 a 3, mas pode ser maior ou menor dependendo da quantidade de outliers.
# A classe utilizada no sklearn é StandardScaler, que faz a padronização de forma automática.

scaler = StandardScaler() #chamando o metodo de padronização dos dados (média e std)

scaler.fit(X_train)# qual média e std será utilizado para o escalonamento

x_train_standard_scaled = scaler.transform(X_train)
x_test_standard_scaled  = scaler.transform(X_test)

print(x_train_standard_scaled)
print('Idades padronizadas')

from sklearn.neighbors import KNeighborsClassifier
#Essa classe implementa o algoritmo KNN (K-Nearest Neighbors), que é um algoritmo de aprendizado supervisionado usado para classificação e regressão. Ele funciona encontrando os k vizinhos com característicasmais próximas de um ponto de dados e tomando uma decisão com base nas classes desses vizinhos.

#Testando sem normalização ou padronização
model = KNeighborsClassifier(n_neighbors=3)

# Treinar o modelo
model.fit(X_train, y_train)

# Fazer previsões no conjunto de teste
y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score

# Avaliar a precisão do modelo
accuracy = accuracy_score(y_test, y_pred)
print(f'Acurácia: {accuracy:.2f} não é um bom modelo, pois a acurácia é baixa. O modelo não está conseguindo prever corretamente os dados de teste.')


#Testando com a Nomalização Min-Max
model_min_max = KNeighborsClassifier(n_neighbors=3)

# Treinar o modelo
model_min_max.fit(x_train_min_max_scaled, y_train)

# Fazer previsões no conjunto de teste
y_pred_min_max = model.predict(x_test_min_max_scaled)

accuracy_min_max = accuracy_score(y_test, y_pred_min_max)
print(f'Acurácia: {accuracy_min_max:.2f}, melhorou um pouco, mas ainda não é um bom modelo, pois a acurácia é baixa. O modelo não está conseguindo prever corretamente os dados de teste.')

#Testando com a Padronização Z-Score

model_standard = KNeighborsClassifier(n_neighbors=10)

# Treinar o modelo
model_standard.fit(x_train_standard_scaled, y_train)

# Fazer previsões no conjunto de teste
y_pred_standard = model.predict(x_test_standard_scaled)

accuracy_strandard = accuracy_score(y_test, y_pred_standard)
print(f'Acurácia: {accuracy_strandard:.2f}, o mesmo que o modelo anterior.')

#Testando com a Padronização Z-Score e variando o número de vizinhos (k) de 1 até 20.
for k in range(1, 21):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(x_train_standard_scaled, y_train)

    y_pred = model.predict(x_test_standard_scaled)

    accuracy = accuracy_score(y_test, y_pred)

    print(f'K = {k} | Acurácia: {accuracy:.2f}')
    print('O melhor modelo é com k = 6, pois é o menor valor que resulta na maior acurácia. O modelo está conseguindo prever corretamente os dados de teste.')