import pandas as pd
dataset = pd.read_csv("housing.csv")
pd.set_option('display.max_columns', None) #mostra todas as colunas, pois antes estava resumindo porque tinham muitas colunas
print(dataset.head())
import os

print("Diretório de execução:", os.getcwd())
print("Arquivos nessa pasta:", os.listdir())

# para deixar todas as saídas com os mesmos valores obtidos na live.
import numpy as np
np.random.seed(42)
import os

# Para plots bonitinhos
import matplotlib as inline
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rc('axes', labelsize=14)
mpl.rc('xtick', labelsize=12)
mpl.rc('ytick', labelsize=12)


print('tamanho da base de dados:', dataset.shape)


dataset.info()
print('Observe que total_bedrooms possui 20433 de valores não nulos (preenchidos), ou seja, 207 bairros não possuem características de total_bedrooms, ou seja, possuem valores nulos. Portanto, precisamos tratar esses valores nulos antes de treinar o modelo de regressão linear múltipla.')
print('Além disso, observe que a variável ocean_proximity é categórica, ou seja, não é numérica. Portanto, precisamos transformar essa variável em numérica antes de treinar o modelo de regressão linear múltipla.')

set(dataset["ocean_proximity"])

print(dataset["ocean_proximity"].value_counts()) 
print('Analisando a única variável do tipo texto, para transformá-la em numérica.')

print(dataset.describe())
print('Informações gerais dos imóveis, como média, desvio padrão, valores mínimos e máximos, etc.')


import matplotlib.pyplot as plt
dataset.hist(bins=50, figsize=(20,15))
plt.show(block=False)
plt.pause(1)
plt.close("all")
print('Analisando nos histogramas os dados discrepantes, como em valor e idade do imóvel.')

from sklearn.model_selection import train_test_split

df_train, df_test = train_test_split(dataset, test_size = 0.2, random_state = 7)
print(len(df_train), "treinamento +", len(df_test), "teste")
print('Dividindo a base de dados em 80% para treinamento e 20% para teste')

import matplotlib.pyplot as plt
dataset["median_income"].hist()
plt.show(block=False)
plt.pause(1)
plt.close("all")
print('Analisando a variável median_income, que é a renda média dos moradores do bairro')

# Separando a variável median_income em categorias, para que possamos fazer uma amostragem estratificada com base nessas categorias. Isso é feito para garantir que a distribuição da variável median_income seja representativa em ambos os conjuntos de treinamento e teste.
# Divida por 1,5 para limitar o número de categorias de renda
# dividindo o valor da coluna "median_income" de cada entrada pelo valor 1,5 e, em seguida, arredondando o resultado para cima usando a função
# np.ceil() (da biblioteca NumPy). Isso cria uma nova coluna chamada "income_cat" no dataset que contém os valores das categorias de renda após
# a divisão e arredondamento.

dataset["income_cat"] = np.ceil(dataset["median_income"] / 1.5) # ceil para arredondar valores para cima

# Rotule aqueles acima de 5 como 5.
# os valores na coluna "income_cat" que forem maiores ou iguais a 5 são substituídos por 5. Isso é feito usando a função .where() do pandas.
# Basicamente, se o valor em "income_cat" for menor que 5, ele permanece o mesmo; caso contrário, é substituído por 5.

dataset["income_cat"].where(dataset["income_cat"] < 5, 5.0, inplace=True)

#cut do Pandas, que é comumente usada para dividir um conjunto de dados em intervalos discretos chamados de "bins" (intervalos ou faixas)
dataset["income_cat"] = pd.cut(dataset["median_income"],
                               bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                               labels=[1, 2, 3, 4, 5])

print(dataset["income_cat"].value_counts())

#Repare que agora está separado por categorias, e podemos fazer uma amostragem estratificada com base nessas categorias. Isso é feito para garantir que a distribuição da variável median_income seja representativa em ambos os conjuntos de treinamento e teste.
dataset["income_cat"].hist()
plt.show(block=False)
plt.pause(1)
plt.close("all")

#Realiza """"amostragem estratificada""""" com base na variável income_cat, garantindo que a distribuição das categorias de renda seja representativa em ambos os conjuntos de treinamento e teste.
from sklearn.model_selection import StratifiedShuffleSplit

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(dataset, dataset["income_cat"]):
    strat_train_set = dataset.loc[train_index]
    strat_test_set = dataset.loc[test_index]


# Analisando as proporções de teste em %
print("Proporções de teste:")
print(strat_test_set["income_cat"].value_counts() / len(strat_test_set))

# Analisando as proporções de treino em %
print("Proporções de treino:")
print(strat_train_set["income_cat"].value_counts() / len(strat_train_set))

# Removendo o income_cat das bases de treino e teste
# O uso do termo set_ é uma convenção para indicar que é uma variável temporária que itera sobre um conjunto de dados (um conjunto de treinamento ou um conjunto de teste).

for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)

#Analisando dados geográficos
housing = strat_train_set.copy()

# Gráfico de dispersão geográfica
housing.plot(kind="scatter", x="longitude", y="latitude")
plt.show(block=False)
plt.pause(1)
plt.close("all")

# Gráfico com transparência maior para visualizar a concentração de imóveis
housing.plot(kind="scatter", x="longitude", y="latitude", alpha=0.1)
plt.show(block=False)
plt.pause(1)
plt.close("all")
# Gráfico geográfico com informações adicionais
housing.plot(kind="scatter", x="longitude", y="latitude", alpha=0.4,
    s=housing["population"]/100, label="population", figsize=(10,7),
    c="median_house_value", cmap=plt.get_cmap("jet"), colorbar=True,
    sharex=False)
plt.legend()
plt.show(block=False)
plt.pause(1)
plt.close("all")

#Buscando correlação entre as variáveis
corr_matrix = housing.corr(numeric_only=True)
print(corr_matrix["median_house_value"].sort_values(ascending=False))
print('correlação de renda média de 0.68, o mais proximo valor médio da casa.')

# from pandas.tools.plotting import scatter_matrix
from pandas.plotting import scatter_matrix

attributes = ["median_house_value", "median_income", "total_rooms",
              "housing_median_age"]
scatter_matrix(housing[attributes], figsize=(12, 8))
plt.show(block=False)
plt.pause(1)
plt.close("all")

housing.plot(kind="scatter", x="median_income", y="median_house_value",
             alpha=0.1)
plt.axis([0, 16, 0, 550000])
plt.show(block=False)
plt.pause(1)
plt.close("all")
#Como o limite do valor da casa é 500.000, podemos ver que existem muitos pontos de dados que estão agrupados nesse limite, o que pode afetar a análise de regressão linear múltipla. Portanto, vamos remover esses pontos de dados para melhorar a análise.

#o primeiro remove as outras variaveis e o segundo mantem a variavel que quer prever 
housing = strat_train_set.drop("median_house_value", axis=1) # apagando a target para a base de treino (nosso x)
housing_labels = strat_train_set["median_house_value"].copy() #armazenando a target (nosso y)

#axis=1 remove colunas e axis=0 remove linhas. 
#target = variável que queremos prever.

# listando as colunas nulas
sample_incomplete_rows = housing[housing.isnull().any(axis=1)].head()
print(sample_incomplete_rows)
print('A coluna com números nulos está em total_bedrooms.')

print(housing.isnull().sum()) #verificando a quantidade de valores nulos por coluna
print('158 quartos nulos')

#Opção 1, estratégia simples

# Calculando a mediana
median = housing["total_bedrooms"].median()

# Substituindo os valores nulos
housing["total_bedrooms"] = housing["total_bedrooms"].fillna(median)

# Verificando se funcionou
print(housing.isnull().sum())
print('Agora números nulos é igual a 0')

print(housing.loc[sample_incomplete_rows.index])
print('158 quartos nulos foram substituídos pela mediana, que é 433.0 quatos em uma região')

# Opção 2, mais complexo 
try:
    from sklearn.impute import SimpleImputer # Scikit-Learn 0.20+
except ImportError:
    from sklearn.preprocessing import Imputer as SimpleImputer

imputer = SimpleImputer(strategy="median")    

housing_num = housing.drop('ocean_proximity', axis=1)
imputer.fit(housing_num) # calculando a mediana de cada atributo e armazenando o resultado na variável statistics_

print(imputer.statistics_)
print('mediana de cada atributo usando as classes do Scikit-Learn')

X = imputer.transform(housing_num) # o resultado é um array.
#Aplicando o Imputer "treinado" na base para substituir valores faltantes perdidos pela mediana:
print(X)
print('substituindo valores faltantes perdidos pela mediana, usando as classes do Scikit-Learn')


#transformando o array em DataFrame, para melhor visualização
housing_tr = pd.DataFrame(X, columns=housing_num.columns,index=housing.index)
print(housing_tr)

housing_cat = housing[['ocean_proximity']]
print(housing_cat.head(10))
print('pegando os valores categóricos, que são os valores de texto, e armazenando em uma variável separada')

#transformando os valores categóricos em valores numéricos, usando a classe OrdinalEncoder do Scikit-Learn. A classe OrdinalEncoder transforma os valores categóricos em valores numéricos, atribuindo um número inteiro para cada categoria. Por exemplo, a categoria "NEAR BAY" será transformada em 0, a categoria "INLAND" será transformada em 1, e assim por diante.
#Opção 1, mais simples, usando OrdinalEncoder do Scikit-Learn. A classe OrdinalEncoder transforma os valores categóricos em valores numéricos, atribuindo um número inteiro para cada categoria. Por exemplo, a categoria "NEAR BAY" será transformada em 0, a categoria "INLAND" será transformada em 1, e assim por diante.
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

housing_cat = housing[['ocean_proximity']]

ordinal_encoder = OrdinalEncoder()

housing_cat_encoded = ordinal_encoder.fit_transform(housing_cat)

print(housing_cat_encoded[:10])
print('transformando os valores categóricos em valores numéricos, usando a classe OrdinalEncoder do Scikit-Learn. ')

print(ordinal_encoder.categories_)
print('mostrando as categorias que foram transformadas em valores numéricos, usando a classe OrdinalEncoder do Scikit-Learn. ')

#Opção 2, mais complexo, usando OneHotEncoder do Scikit-Learn. A classe OneHotEncoder transforma os valores categóricos em valores numéricos, criando uma coluna para cada categoria e atribuindo um valor 1 para a categoria correspondente e 0 para as demais categorias. Por exemplo, a categoria "NEAR BAY" será transformada em [1, 0, 0, 0, 0], a categoria "INLAND" será transformada em [0, 1, 0, 0, 0], e assim por diante.
from sklearn.preprocessing import OneHotEncoder

cat_encoder = OneHotEncoder(sparse_output=False)

housing_cat_1hot = cat_encoder.fit_transform(housing_cat)

print(housing_cat_1hot)
print('transformando os valores categóricos em valores numéricos, usando a classe OneHotEncoder do Scikit-Learn. A classe OneHotEncoder transforma os valores categóricos em valores numéricos, criando uma coluna para cada categoria e atribuindo um valor 1 para a categoria correspondente e 0 para as demais categorias. Por exemplo, a categoria "NEAR BAY" será transformada em [1, 0, 0, 0, 0], a categoria "INLAND" será transformada em [0, 1, 0, 0, 0], e assim por diante.')

#Criando Pipelines
#Pipelines são uma forma de encadear várias etapas de pré-processamento e modelagem em um único objeto. Isso facilita a aplicação das mesmas transformações em novos dados, além de tornar o código mais limpo e organizado.
#o StandardScaler é uma classe do Scikit-Learn que padroniza os dados, ou seja, transforma os dados para que tenham média 0 e desvio padrão 1. Isso é importante para que os algoritmos de aprendizado de máquina funcionem melhor, pois muitos algoritmos assumem que os dados estão em uma escala semelhante.
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy="median")), #substituindo valores nulos pela mediana
        ('std_scaler', StandardScaler()), # padronizando as escalas dos dados
    ])

housing_num_tr = num_pipeline.fit_transform(housing_num)

print(housing_num_tr)
#house_num_tr é um array numpy, que é uma estrutura de dados do Python que permite armazenar e manipular grandes conjuntos de dados de forma eficiente. O array numpy é uma matriz multidimensional, ou seja, pode ter várias dimensões (linhas e colunas). No caso do house_num_tr, ele tem 16512 linhas e 8 colunas, correspondendo aos 16512 imóveis e às 8 variáveis numéricas do dataset.

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

num_attribs = list(housing_num)
cat_attribs = ["ocean_proximity"]

full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs), #tratando as variáveis numéricas (chamando a pipeline de cima)
        ("cat", OneHotEncoder(), cat_attribs), # tratando as variáveis categóricas
    ])

housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared)
print('housing_prepared é um array numpy, que é uma estrutura de dados do Python que permite armazenar e manipular grandes conjuntos de dados de forma eficiente. O array numpy é uma matriz multidimensional, ou seja, pode ter várias dimensões (linhas e colunas). No caso do housing_prepared, ele tem 16512 linhas e 16 colunas, correspondendo aos 16512 imóveis e às 16 variáveis (8 numéricas e 8 categóricas) do dataset.')
print(housing_prepared.shape)
print('housing_prepared.shape é uma tupla que representa as dimensões do array numpy housing_prepared. A primeira dimensão (16512) representa o número de linhas (ou seja, o número de imóveis), e a segunda dimensão (16) representa o número de colunas (ou seja, o número de variáveis).')
print(np.ndarray)
print('np.ndarray é a classe do NumPy que representa um array multidimensional. O array numpy é uma estrutura de dados do Python que permite armazenar e manipular grandes conjuntos de dados de forma eficiente. O array numpy é uma matriz multidimensional, ou seja, pode ter várias dimensões (linhas e colunas).')


column_names = [
    'longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms',
    'population', 'households', 'median_income', '<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']

# Transformar o array em DataFrame
housing_df = pd.DataFrame(data=housing_prepared, columns=column_names)

# Exibir o DataFrame resultante
print(housing_df.shape)

#Agora os dados estão prontos para serem usados em um modelo de regressão linear múltipla. O próximo passo é treinar o modelo usando os dados preparados e avaliar seu desempenho.