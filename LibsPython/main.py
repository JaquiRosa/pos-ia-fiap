# Lib Nump para cálculos matemáticos, np está calculando a média dos elementos do array data.
import numpy as np
data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
mean = np.mean(data)
print(mean)

#Lib Pandas para manipulação de dados, tabelas e colunas nomedas, lê arquivos CSV, pd está criando um DataFrame a partir de um dicionário.

import pandas as pd
data = pd.DataFrame({
    'column_name': [10, 20, 30, 40, 50, 60, 70]
})
mean_value = data['column_name'].mean()
print(mean_value)

# Lib Matplotlib para visualização de dados, plt está criando um gráfico de linha com os valores de x e y.
import matplotlib.pyplot as plt
x = [1, 2, 3, 4, 5]
y = [2, 3, 5, 7, 11]
plt.plot(x, y)
plt.show()

# Lib Seaborn para visualização de dados, sns está criando um gráfico de histograma com os valores do array data.

import seaborn as sns
import matplotlib.pyplot as plt

data = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
sns.histplot(data)
plt.show()

# Lib Scikit-learn para aprendizado de máquina, LinearRegression está treinando um modelo de regressão linear com os dados X e y.

from sklearn.linear_model import LinearRegression
import numpy as np

X = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
y = np.dot(X, np.array([1, 2])) + 3

model = LinearRegression().fit(X, y)
print(model.coef_)

# Lib TensorFlow para aprendizado profundo, tf está criando e treinando um modelo de rede neural com os dados X e y.

import tensorflow as tf
import numpy as np

# Exemplo de dados de entrada
# X: matriz com 100 amostras e 3 características
# y: vetor de saída com 100 valores
X = np.random.random((100, 3))
y = np.random.random((100, 1))

# Definindo o modelo usando Input
inputs = tf.keras.Input(shape=(3,))
x = tf.keras.layers.Dense(10, activation='relu')(inputs)
outputs = tf.keras.layers.Dense(1)(x)
model = tf.keras.Model(inputs=inputs, outputs=outputs)

# Compilando o modelo
model.compile(optimizer='adam', loss='mean_squared_error')

# Treinando o modelo
model.fit(X, y, epochs=5)

# Lib TensorFlow Keras para aprendizado profundo, Sequential está criando e treinando um modelo de rede neural sequencial com os dados X e y.

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

# Exemplo de dados de entrada
# X: matriz com 100 amostras e 8 características
# y: vetor de saída com 100 valores binários (0 ou 1)
X = np.random.random((100, 8))
y = np.random.randint(2, size=(100, 1))

# Definindo o modelo
model = Sequential()
model.add(Dense(12, input_dim=8, activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# Compilando o modelo
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Treinando o modelo
model.fit(X, y, epochs=150, batch_size=10)


# Lib PyTorch para aprendizado profundo, nn está criando e treinando um modelo de rede neural simples com os dados X e y.

import torch
import torch.nn as nn
import torch.optim as optim

# Exemplo de dados de entrada
# X: matriz com 100 amostras e 3 características
# y: vetor de saída com 100 valores
X = torch.randn(100, 3)  # Gera uma matriz de 100x3 com valores aleatórios
y = torch.randn(100, 1)  # Gera um vetor de 100x1 com valores aleatórios

class SimpleNN(nn.Module):
   def __init__(self):
       super(SimpleNN, self).__init__()
       self.fc1 = nn.Linear(3, 10)
       self.fc2 = nn.Linear(10, 1)

   def forward(self, x):
       x = torch.relu(self.fc1(x))
       x = self.fc2(x)
       return x

model = SimpleNN()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(100):
   optimizer.zero_grad()
   outputs = model(X)
   loss = criterion(outputs, y)
   loss.backward()
   optimizer.step()
   print(f'Epoch [{epoch+1}/100], Loss: {loss.item():.4f}')