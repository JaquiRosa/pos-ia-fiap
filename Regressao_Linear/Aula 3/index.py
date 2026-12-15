#Redução de dimensionalidade = Redução de colunas/variáveis para reduzir a complexidade do modelo. 
#PCA = Principal Component Analysis (Análise de Componentes Principais) 

# Vamos então trabalhar com um exemplo clássico para entendermos melhor o conceito na prática!
# Vamos importar o dataset iris
from sklearn import datasets
import pandas as pd

#iris é um data set do sklearn para fins de estudos, que contém informações sobre 3 espécies de flores (Setosa, Versicolor e Virginica) e suas características (largura e comprimento das pétalas e sépalas). O objetivo é prever a espécie da flor com base nessas características.
iris = datasets.load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['Target'] = iris.get('target')
print(df.head())

# A seguir, iremos separar todas as colunas na lista de ‘recursos’ para uma variável ‘X’ e a variável ‘destino’ para ‘y’.
features = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
X = df[features].values
y = df['Target'].values

from sklearn.preprocessing import StandardScaler
# Normalizando os dados utilizando o standardScaler
# (Padroniza as features removendo a média e escala a variância a uma unidade.
# Isso significa que para cada feature, a média seria 0, e o Desvio Padrão seria 1)
# Fórmula : Z= x - mean(x) / std(x)
X = StandardScaler().fit_transform(X)
#Visualizando nossos dados padronizados
df_padronizado = pd.DataFrame(data=X, columns=features)
print(df_padronizado.head())

# importando PCA da biblioteca sklearn
from sklearn.decomposition import PCA
# Instanciando o pca e a quantidade de componentes que desejamos obter
pca = PCA(n_components=2)
# Aplicando PCA nas nossas features
principalComponents = pca.fit_transform(X)

# Criando um novo dataframe para visualizarmos como ficou nossos dados reduzidos com o PCA
df_pca = pd.DataFrame(data = principalComponents,
                  columns = ['PC1', 'PC2'])

target = pd.Series(iris['target'], name='target')
result_df = pd.concat([df_pca, target], axis=1)
print(result_df)

#Como saber se o PCA foi eficiente? O PC1 ou PC2? Abaixo vamos avaliar a variabilidade de cada componente principal. Quanto maior a variância, mais informação o componente principal carrega.
print('Variance of each component:', pca.explained_variance_ratio_)
print(f'Total do PC1:72,96% e PC2:22,85%. O PC1 carrega mais informações.' )
print('\n Total Variance Explained:', round(sum(list(pca.explained_variance_ratio_))*100, 2))
print('variáveis viraram 2, antes era 1. Comprimento da sépala, Largura da sépala,Comprimento da pétala e Largura da pétala. Agora são duas variáveis, que são PC1 e PC2, juntas guardam 95,81% da informação do dataset original. Ou seja, conseguimos reduzir a dimensionalidade do dataset sem perder muita informação.')

## **Quantos componentes escolher para meu conjunto de dados?**
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Crie uma lista para armazenar os resultados
results = []
# Dados de exemplo (substitua pelo seu conjunto de dados X)
X = df_padronizado
# Faça um loop de 2 a 4 componentes
for n in range(2, 5): #o último numero (5) não é incluso, então vai de 2 a 4
    # Crie o objeto PCA
    pca = PCA(n_components=n)
    # Ajuste o PCA aos seus dados
    pca.fit(X)
    # Calcule a variância explicada cumulativa e adicione aos resultados
    explained_variance = np.sum(pca.explained_variance_ratio_)
    results.append(explained_variance)
# Crie o gráfico
plt.figure(figsize=(15, 8))
plt.plot(range(2, 5), results, marker='o', linestyle='-', color='b')
plt.xlabel('Número de Componentes')
plt.ylabel('Variância Explicada Cumulativa (%)')
plt.title('Variância Explicada Cumulativa por Componentes do PCA')
plt.grid(True)
# Adicione rótulos aos pontos de dados
for i, (n_components, explained_var) in enumerate(zip(range(2, 5), results)):
    plt.text(n_components, explained_var, f'Componente {n_components}', ha='right', va='bottom')
plt.show()
print('O gráfico acima mostra a variância explicada cumulativa em função do número de componentes. Podemos observar que a partir de 2 componentes, já conseguimos explicar uma grande parte da variância dos dados. Portanto, escolher 2 componentes é uma boa escolha para este conjunto de dados, e no máximo 3, não há necessidade de 100%.')

##EXERCÍCIO PRÁTICO##

pd.set_option('display.max_columns', None) #Comando para mostrar todas as colunas do dataframe

# Vamos carregar o arquivo csv em nosso drive e analisarmos o nosso dataframe
df_fifa = pd.read_csv("players_22.csv")

print(df_fifa.shape) # Imprime o número de linhas e colunas do dataframe, são 110 coluna. 

# Criando dataframe somente com nossas variáveis numericas
df_fifa_numerico = df_fifa.select_dtypes([np.number])
# Calcula a matriz de correlação
correlation_matrix = df_fifa_numerico.corr()
#print(correlation_matrix)
print('Correlacionando as variáveis do dataset.')

import matplotlib.pyplot as plt
import seaborn as sns
# Visualização da matriz de correlação
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, cmap='coolwarm', annot=False, fmt=".2f", linewidths=.5) #heatmap = mapa de calor do matplotlib.
plt.title('Matriz de Correlação')
plt.show()

# Vamos verificar quantidades de nulos em nosso dataframe, não podemos aplicar o PCA
# se nossos dados tiverem linhas nulas, devemos tratar esses casos caso ocorram
# Existem diversas técnicas para tratar dados nulos, o método de escolha depende muito do seu objetivo
print(df_fifa_numerico.isnull().sum())
print('Acima está a quantidade de nulos, e são bastante.')

from sklearn.impute import SimpleImputer
# Preenche os valores NaN com a média das colunas
imputer = SimpleImputer(strategy='mean')
df_fifa_numerico = pd.DataFrame(imputer.fit_transform(df_fifa_numerico), columns=df_fifa_numerico.columns)

# Padroniza as variáveis
scaler = StandardScaler()
df_fifa_padronizado = scaler.fit_transform(df_fifa_numerico)
# Calcula a variância explicada acumulada
pca = PCA()
pca.fit(df_fifa_padronizado)
variancia_cumulativa = np.cumsum(pca.explained_variance_ratio_)
# Visualização da variância explicada acumulada
plt.plot(range(1, len(variancia_cumulativa) + 1), variancia_cumulativa, marker='o')
plt.xlabel('Número de Componentes Principais')
plt.ylabel('Variância Acumulada Explicada')
plt.title('Variância Acumulada Explicada pelo PCA')
plt.show()
print('O gráfico acima mostra a variância explicada acumulada em função do número de componentes principais. Podemos observar que a partir de 20 componentes, já conseguimos explicar uma grande parte da variância dos dados. Portanto, escolher 20 componentes é uma boa escolha para este conjunto de dados. Porém pode-se pensar em trabalhar com 10 componentes, na faixa dos 0.8 de variabilidade.')

# Vamos definir um limiar de 80%, ou seja, queremos obter uma porcentagem de explicancia sobre
# nossos dados de igual a 80%
limiar_de_variancia = 0.80

# Encontrar o número de componentes necessários para atingir ou ultrapassar o limiar
num_de_pca = np.argmax(variancia_cumulativa >= limiar_de_variancia) + 1

print(f"Número de Componentes para {limiar_de_variancia * 100}% da Variância: {num_de_pca}")

# Por fim vamos então utilizar nosso número de PCA desejado e reduzir nossas 59 columns para 10

# Inicializa o objeto PCA
pca = PCA(n_components=num_de_pca)
# Aplica o PCA aos dados padronizados
principal_components = pca.fit_transform(df_fifa_padronizado)

# Exibe a proporção de variância explicada
explained_variance_ratio = pca.explained_variance_ratio_
print(explained_variance_ratio)
print(f'Ou seja, os componentes juntos somam 80.4% da variabilidade dos dados. Reduzimos de 59 para 10 colunas, sem perder muita informação.')

# Pegando o número de componentes principais gerados
num_components = principal_components.shape[1]
# Gerando uma lista para cada PCA
column_names = [f'PC{i}' for i in range(1, num_components + 1)]
# Criando um novo dataframe para visualizarmos como ficou nossos dados reduzidos com o PCA
pca_df = pd.DataFrame(data=principal_components, columns=column_names)
print(pca_df.head())
print(f'{pca_df.shape[0]} linhas e {pca_df.shape[1]} colunas') 

# Criar histogramas para cada coluna e verificar se as curvas são normais (curvas caussianas). Se não forem, podemos aplicar o PCA, mas se forem, o PCA não é necessário.
plt.figure(figsize=(15, 8))
for i, col in enumerate(pca_df.columns[:10]):
    plt.subplot(2, 5, i + 1)  # Aqui, ajustei para 2 linhas e 5 colunas
    sns.histplot(pca_df[col], bins=20, kde=True)
    plt.title(f'Histograma {col}')
plt.tight_layout()
plt.show()

#Para ter certezsa se as curvas são normais ou não, podemos aplicar o teste de shapiro, que é um teste estatísctico.
from scipy.stats import shapiro
# Vamos olhar para cada coluna a normalidade após a redução de dimensionalidade
for column in pca_df.columns:
    stat, p_value = shapiro(pca_df[column])
    print(f'Variável: {column}, Estatística de teste: {stat}, Valor p: {p_value}')

    # Você pode então interpretar o valor p para determinar se a variável segue uma distribuição normal
    if p_value > 0.05:
        print(f'A variável {column} parece seguir uma distribuição normal.\n')
    else:
        print(f'A variável {column} não parece seguir uma distribuição normal.\n')
print('Nenhuma das componentes principais apresentou distribuição normal segundo o teste de Shapiro-Wilk (p-valor < 0,05). Entretanto, isso não impede a aplicação do PCA, pois a normalidade não é um requisito desse método. O PCA utiliza a variância e as relações entre as variáveis para reduzir a dimensionalidade dos dados.')


