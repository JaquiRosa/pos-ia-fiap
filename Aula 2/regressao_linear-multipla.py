import pandas as pd
dataset = pd.read_csv("housing.csv")
pd.set_option('display.max_columns', None) #mostra todas as colunas, pois antes estava resumindo porque tinham muitas colunas
print(dataset.head())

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


import matplotlib.pyplot as plot
dataset.hist(bins=50, figsize=(20,15))
plot.show()
print('Analisando nos histogramas os dados discrepantes, como em valor e idade do imóvel.')

from sklearn.model_selection import train_test_split

df_train, df_test = train_test_split(dataset, test_size = 0.2, random_state = 7)
print(len(df_train), "treinamento +", len(df_test), "teste")
print('Dividindo a base de dados em 80% para treinamento e 20% para teste')

