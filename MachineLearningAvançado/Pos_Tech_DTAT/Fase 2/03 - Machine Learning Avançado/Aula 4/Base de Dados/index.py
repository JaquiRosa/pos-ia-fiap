import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn import tree

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import export_graphviz

#subindo a base de dados
dados = pd.read_csv("card_transdata.csv", sep=",")

print(dados.head())

print(dados.isnull().sum())
dados = dados.dropna() #remove os nulos
print(dados.head())

#analisando correlações
correlation_matrix = dados.corr().round(2)

fig, ax = plt.subplots(figsize=(8,8))
sns.heatmap(data=correlation_matrix, annot=True, linewidths=.5, ax=ax)
plt.show()

print(dados.head())

#Separando os dados
x = dados.drop(columns=['fraud'])
y = dados['fraud'] #O que eu quero prever. (Target)

#Separando em bases de treino e teste
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=7)

dt = DecisionTreeClassifier(random_state=7, criterion='entropy', max_depth = 2) # Modelo de árvore de decisão do Sklearn
#Entropy: mede a desordem ou mistura das classes, quanto mais alta, mais misturadas estão, o ideal é mais baixo
#max_depth = máximo de ramificações

dt.fit(x_train, y_train)
y_predito = dt.predict(x_test)
tree.plot_tree(dt)
plt.show()


label_names = [
    'distance_from_home',
    'distance_from_last_transaction',
    'ratio_to_median_purchase_price',
    'repeat_retailer',
    'used_chip',
    'used_pin_number',
    'online_order'
]

# Nomes das classes que queremos prever
class_names = ['Fraude', 'Não Fraude']

fig, ax = plt.subplots(figsize=(22, 12), dpi=150)

tree.plot_tree(
    dt,
    feature_names=label_names,
    class_names=class_names,
    filled=True,
    rounded=False,
    fontsize=11,
    proportion=False,
    impurity=True,
    ax=ax
)

plt.tight_layout()
plt.show()

# Metricas de precisão, revocação, f1-score e acurácia.
print(accuracy_score(y_test, y_predito)) #relatório de validação das métrica de desempenho.
print('A acurácia é de 0.96675')





#### Random Forest ####

#Ele é mais robusto e pesado para rodar
#Random Forest (Floresta Aleatória) é um algoritmo de Machine Learning que combina várias árvores de decisão para realizar previsões. 
# Cada árvore gera uma resposta e o resultado final é definido por votação (classificação) ou média (regressão).
#Seu objetivo é aumentar a precisão e reduzir o risco de overfitting em comparação com uma única árvore de decisão.

rf = RandomForestClassifier(n_estimators=5, max_depth = 2,  random_state=7)

rf.fit(x_train, y_train)

estimator = rf.estimators_

y_predito_random_forest = rf.predict(x_test)

# Metricas de precisão, revocação, f1-score e acurácia.
print(accuracy_score(y_test, y_predito_random_forest)) #relatório de validação das métrica de desempenho.
print('Acurácia de 0.953217683268047')

class_names = ['Não Fraude', 'Fraude']
label_names = ['distance_from_home', 'distance_from_last_transaction',	'ratio_to_median_purchase_price',	'repeat_retailer',	'used_chip',	'used_pin_number',	'online_order']

fig, axes = plt.subplots(nrows = 1,ncols = 1,figsize = (4,4), dpi=800)
tree.plot_tree(rf.estimators_[0],
               feature_names = label_names,
               class_names=class_names,
               filled = True);
fig.savefig('rf_individualtree.png')
plt.show()


#Plotando todas as árvores

fig, axes = plt.subplots(nrows = 1,ncols = 5,figsize = (10,2), dpi=900)
for index in range(0, 5):
    tree.plot_tree(rf.estimators_[index],
                   feature_names = label_names,
                   class_names=class_names,
                   filled = True,
                   ax = axes[index]);

    axes[index].set_title('Estimator: ' + str(index), fontsize = 11)
plt.show()
fig.savefig('rf_5trees.png')

print (rf.score(x_train, y_train))
print(rf.score(x_test, y_test))

# O **score** nos dá uma visão da precisão média da floresta aleatória nos dados fornecidos