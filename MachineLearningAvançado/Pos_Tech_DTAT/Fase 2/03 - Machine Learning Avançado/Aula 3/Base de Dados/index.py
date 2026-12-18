### K-Means X DBSCAN


### APRENDIZADO SUPERVISIONADO K-MEANS ###

#Desvantagem do modelo é que ele é sensível à Outliers. Não se deve remover os Outliers de cara, e sim entender o que significa
#Esses valores discrepantes, se for erro de cadastro deve ser removido, se for apenas uma exceção deve ser estudado, uma forma de 
#Manter esses Outliers sem deslocamento do centro do agrumento é o DBSCAN, ele consegue identificar os ruídos sem força-los a pertencer a um grupo. 
#K é a quantidade de Grupos que escolhemos. 

import pandas as pd

# Plot dos gráficos
import matplotlib.pyplot as plt
from matplotlib import colors
import seaborn as sns

# Algoritmos de Agrupamento
from sklearn.cluster import KMeans, DBSCAN

# Avaliacao de desemepnho
from sklearn.metrics import adjusted_rand_score, silhouette_score
dados = pd.read_csv("mall.csv", sep=',')
print(dados.shape) #vendo o tamanho da tabela
print(dados.head()) #vendo as 5 primeiras linhas da tabela

print(dados.isnull().sum()) #vendo quantos números nulos existem 
print(dados.describe()) # estatística descritiva básica (mínimo, máximo, média, 25, 50 e 75% e desvio padrão/std)
dados['Annual Income (k$)'].median() #mediana
dados.hist(figsize=(12,12))#histograma, 12,12 medida da figura em polegadas. O histograma plota somente variáveis numéricas.
plt.show(block=False)
plt.pause(0.5)
plt.close()

plt.figure(figsize=(6,4))
sns.heatmap(dados[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].corr(method = 'pearson'), annot=True, fmt=".1f");
#Seaborn-sns heatmap é um mapa de calor
# plt.show(block=False)
plt.pause(0.5)
plt.close()


print(dados['Gender'].value_counts())
# 112 Mulheres e 88 Homens

sns.pairplot(dados, hue="Gender")
#Seaborn pairplot é um gráfico de pontos, hue é diferenciação por cor
plt.show(block=False)
plt.pause(0.5)
plt.close()

#Feature Scaling, é o uso da normalização e padronização dos dados.
#Como é um aprendizado não supervisionado, não tem necessidade.

#### Clusterização ####

from sklearn.preprocessing import StandardScaler, MinMaxScaler #Feature Engineer
scaler = StandardScaler() 
#scaler = MinMaxScaler() 
scaler.fit(dados[['Annual Income (k$)','Spending Score (1-100)']])
dados_Escalonados = scaler.transform(dados[['Annual Income (k$)','Spending Score (1-100)']])
print('Dados Escalonados')
print(dados_Escalonados)

#Sem Feature Scaling__________________________

# Definindo o modelo de clusterizacao. K-MEANS com 6 clusters
kmeans = KMeans(n_clusters=6,random_state=0) #definindo os hiperparametros do algoritmo (definir o número de grupo = cluster)

#Implementando o K-Means nos dados:
kmeans.fit(dados[['Annual Income (k$)','Spending Score (1-100)']])

#Salvando os centroides de cada cluster
centroides = kmeans.cluster_centers_

#Salvando os labels dos clusters para cada exemplo
kmeans_labels = kmeans.predict(dados[['Annual Income (k$)','Spending Score (1-100)']])

#Com Feature Scaling__________________________

# Definindo o modelo de clusterizacao. K-MEANS com 6 clusters
kmeans_escalonados = KMeans(n_clusters=6,random_state=0)

#Implementando o K-Means nos dados:
kmeans.fit(dados_Escalonados)

#Salvando os centroides de cada cluster
centroides_escalonados = kmeans.cluster_centers_

#Salvando os labels dos clusters para cada exemplo
kmeans_labels_escalonado = kmeans.predict(dados_Escalonados)

dados_Escalonados = pd.DataFrame(dados_Escalonados, columns = ['Annual Income (k$)','Spending Score (1-100)'])
print('Dados Escalonados HEAD')
print(dados_Escalonados.head())

dados_Escalonados['Grupos'] = kmeans_labels_escalonado
print('Dados Escalonados HEAD Grupos')
print(dados_Escalonados.head())
dados['Grupos'] = kmeans_labels
print('Dados Escalonados dos Grupos')
print(dados.head())

print(pd.Series(kmeans_labels).value_counts())

print(centroides) #espaço tridimensional (salário e score de gasto)

#Gráfico COM Feature Scaling
# plotando os dados identificando com os seus clusters
plt.scatter(dados_Escalonados[['Annual Income (k$)']],dados_Escalonados[['Spending Score (1-100)']], c=kmeans_labels_escalonado, alpha=0.5, cmap='rainbow')
plt.xlabel('Salario Anual')
plt.ylabel('Pontuação de gastos')

# plotando os centroides
plt.scatter(centroides_escalonados[:, 0], centroides_escalonados[:, 1], c='black', marker='X', s=200, alpha=0.5)
plt.rcParams['figure.figsize'] = (10, 5)
plt.show(block=False)
plt.pause(0.5)
plt.close()

#Gráfico SEM Feature Scaling

# plotando os dados identificando com os seus clusters
plt.scatter(dados[['Annual Income (k$)']],dados[['Spending Score (1-100)']], c=kmeans_labels, alpha=0.5, cmap='rainbow')
plt.xlabel('Salario Anual')
plt.ylabel('Pontuação de gastos')
# plotando os centroides
plt.scatter(centroides[:, 0], centroides[:, 1], c='black', marker='X', s=200, alpha=0.5)
plt.rcParams['figure.figsize'] = (10, 5)
plt.show(block=False)
plt.pause(0.5)
plt.close()

#Método "Cotovelo" para escolher o número de K
#Neste caso escolhemos 5K, observe o gráfico abaixo, A ideia do método do cotovelo (Elbow Method) é encontrar o ponto em que adicionar mais clusters deixa de trazer uma redução significativa na inércia.

k = list(range(1, 10))
print(k)

# Armazena o SSE (soma dos erros quadraticos) para cada quantidade de k
sse = []

# Roda o K-means para cada k fornecido
for i in k:
    kmeans = KMeans(n_clusters=i, random_state=0)
    kmeans.fit(dados[['Annual Income (k$)','Spending Score (1-100)']])
    sse.append(kmeans.inertia_) #calculo do erro do k-mens (mudar o centroide dos dados)

plt.rcParams['figure.figsize'] = (10, 5)
# Plota o gráfico com a soma dos erros quadraticos
plt.plot(k, sse, '-o')
plt.xlabel(r'Número de clusters')
plt.ylabel('Inércia')
plt.show(block=False)
plt.pause(0.5)
plt.close()


print(dados.groupby('Grupos')['Age'].mean()) #Média da idade dos grupos

print(dados.groupby('Grupos')['Annual Income (k$)'].mean()) #Média do gasto anual de cada grupo

# Definindo o modelo de clusterizacao. K-MEANS com 5 clusters. Anteriormente foram 6. 
kmeans = KMeans(n_clusters=5,random_state=0)

#Implementando o K-Means nos dados:
kmeans.fit(dados[['Annual Income (k$)','Spending Score (1-100)']])

#Salvando os centroides de cada cluster
centroides = kmeans.cluster_centers_

#Salvando os labels dos clusters para cada exemplo
kmeans_labels = kmeans.predict(dados[['Annual Income (k$)','Spending Score (1-100)']])

# plotando os dados identificando com os seus clusters
plt.scatter(dados[['Annual Income (k$)']],dados[['Spending Score (1-100)']], c=kmeans_labels, alpha=0.5, cmap='rainbow')
plt.xlabel('Salario Anual')
plt.ylabel('Pontuação de gastos')
# plotando os centroides
plt.scatter(centroides[:, 0], centroides[:, 1], c='black', marker='X', s=200, alpha=0.5)
plt.rcParams['figure.figsize'] = (10, 5)
plt.show(block=False)
plt.pause(0.5)
plt.close()


dados_grupo_1 = dados[dados['Grupos'] == 1]

dados_grupo_2 = dados[dados['Grupos'] == 2]

dados_grupo_3 = dados[dados['Grupos'] == 3]

dados_grupo_4 = dados[dados['Grupos'] == 4]


# Renda média anual do grupo 1 (azul)
dados_grupo_1['Annual Income (k$)'].mean()
print("Significado: média do salário anual dos clientes pertencentes ao grupo 1 (azul).")
print("Resultado:", dados_grupo_1['Annual Income (k$)'].mean())


# Renda média anual do grupo 2 (roxo)
dados_grupo_2['Annual Income (k$)'].mean()
print("Significado: média do salário anual dos clientes pertencentes ao grupo 2 (roxo).")
print("Resultado:", dados_grupo_2['Annual Income (k$)'].mean())


# Renda média anual do grupo 3 (laranja)
dados_grupo_3['Annual Income (k$)'].mean()
print("Significado: média do salário anual dos clientes pertencentes ao grupo 3 (laranja).")
print("Resultado:", dados_grupo_3['Annual Income (k$)'].mean())


# Idade média do grupo 1 (azul)
dados_grupo_1['Age'].mean()
print("Significado: idade média dos clientes pertencentes ao grupo 1 (azul).")
print("Resultado:", dados_grupo_1['Age'].mean())


# Idade média do grupo 2 (roxo)
dados_grupo_2['Age'].mean()
print("Significado: idade média dos clientes pertencentes ao grupo 2 (roxo).")
print("Resultado:", dados_grupo_2['Age'].mean())


# Renda média anual do grupo 4 (vermelho)
dados_grupo_4['Annual Income (k$)'].mean()
print("Significado: média do salário anual dos clientes pertencentes ao grupo 4 (vermelho).")
print("Resultado:", dados_grupo_4['Annual Income (k$)'].mean())


# Pontuação média de consumo do grupo 3 (laranja)
dados_grupo_3['Spending Score (1-100)'].mean()
print("Significado: pontuação média de consumo dos clientes pertencentes ao grupo 3 (laranja).")
print("Resultado:", dados_grupo_3['Spending Score (1-100)'].mean())

for grupo in sorted(dados['Grupos'].unique()):

    dados_grupo = dados[dados['Grupos'] == grupo]

    plt.figure(figsize=(6,4))

    sns.heatmap(
        dados_grupo.corr(method='pearson', numeric_only=True),
        annot=True,
        fmt=".1f"
    )

    plt.title(f'Correlação do Grupo {grupo}')
    plt.show(block=False)
    plt.pause(0.5)
    plt.close()


### APRENDIZADO SUPERVISIONADO DBSCAN ###

#O DBSCAN não precisa escolher número de clusters, ele escolhe sozinho, e ele classifica os outliers

#Criando o modelo:
dbscan = DBSCAN(eps=10, min_samples=8) 
#eps= raio da densidade dos dados, distância máxima para considerar pontos vizinhos (grupamento)
# min_samples = quant. de pontos dentro do raio, quantidade mínima de pontos na vizinhança para formar um grupo (densidade)

#Ajustando aos dados
dbscan.fit(dados[['Annual Income (k$)','Spending Score (1-100)']]) #fit = comando para treinar 

dbscan_labels = dbscan.labels_
print(dbscan_labels)
print('Acima, esse array são rótulos (labels) que o DBSCAN atribuiu a cada cliente, os -1 são considerado ruídos ou outliers.')

#Plotando o grafico:
plt.scatter(dados[['Annual Income (k$)']],dados[['Spending Score (1-100)']], c=dbscan_labels, alpha=0.5, cmap='rainbow')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.show()
#Os roxos ele considerou como outliers, considerou muitos ruídos aparentemente sem necessidade, então nesse caso o K-means seria melhor modelo. 

#Plotando o grafico sem os outliers:
#mascara para outlier
mascara = dbscan_labels>=0

#plotando o gráfico
plt.scatter(dados[['Annual Income (k$)']][mascara],dados[['Spending Score (1-100)']][mascara], c=dbscan_labels[mascara], alpha=0.5, cmap='rainbow')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.show()

print(adjusted_rand_score(kmeans_labels,dbscan_labels))
print('0,71519 significa que os dois modelos - K-means e DBSCAN tiveram grande similaridade nos resultados, quanto mais se aproximar de 1, mais semelhante e vice-versa.')

#Método de Silhouette
#Mede o formato do cluster obtido: avalia a distância entre os centros dos clusters, e as distância dos pontos do próprio grupo, nesse caso, queremos maximizar as
# distâncias entre clusters e minimizar a distância entre os pontos do grupo. 
#Valores próximos a -1, significa clusters ruins, próximo a 1, clusters bem separados.

silhouette_score(dados[['Annual Income (k$)','Spending Score (1-100)']],kmeans_labels)
print('0.55 separação dos clusters')
silhouette_score(dados[['Annual Income (k$)','Spending Score (1-100)']],dbscan_labels)
print('0.36 separação dos clusters, um pouco poior que o KMEANS')

