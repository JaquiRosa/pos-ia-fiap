import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Carregando o arquivo EDF

arquivo_edf = "chb24_01.edf"
raw = mne.io.read_raw_edf(arquivo_edf, preload=True)
raw 
print(raw.info)
print(raw.ch_names)
print(f"Taxa de amostragem: {raw.info['sfreq']} Hz ")

# Visualizando os dados brutos
raw.plot(duration=10, n_channels=5) #block=True para manter a janela das imagens abertas até que seja fechada manualmente

# Obtendo os dados brutos
data = raw.get_data()
data.shape
print("Número de canais:")
print(data.shape[0])
print("Número de amostras:")
print(data.shape[1])

#REMOVENDO RUÍDOS COM FILTRO PASSA-BANDA

raw_filtrado = raw.copy().filter(0.5, 40)
raw_filtrado.plot(duration=10, n_channels=5, block=True)
print("Dados filtrados:")
print(raw_filtrado.get_data().shape)


# Leitura do resumo do exame
with open("chb24-summary.txt", 'r') as f:
    conteudo = f.readlines()

    for linha in conteudo[:40]:
        print(linha.strip())


# Definição dos intervalos de crises epilépticas
seizure_intervals_sec = [
    (480, 505),
    (2451, 2476)
]

sfreq = raw.info['sfreq']


# Extraindo o sinal de um canal específico (por exemplo, o primeiro canal)
canal_idx = 0
signal = raw_filtrado.get_data()[canal_idx, :]

time = np.arange(len(signal)) / sfreq

# Visualizando o sinal com os intervalos de crises destacados
plt.figure(figsize=(16, 4))
plt.plot(time, signal, linewidth=0.7)

for i, (start, end) in enumerate(seizure_intervals_sec):
    plt.axvspan(start, end, color="red", alpha=0.25,
                label="Crise" if i == 0 else None)

plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.title("EEG com intervalos de crise destacados")
plt.legend()
plt.show()

## Segmentação do sinal em janelas de 256 amostras com sobreposição de 128 amostras para nao perder nenhuma informação importante

window_size = 256
step = 128

data_filtrada = raw_filtrado.get_data()

windows = []

for start in range(0, data_filtrada.shape[1] - window_size, step):
    segment = data_filtrada[:, start:start + window_size]
    windows.append(segment)

windows = np.array(windows)

print("Formato das janelas:")
print(windows.shape)

print("Quantidade de janelas:", windows.shape[0])
print("Canais por janela:", windows.shape[1])
print("Pontos por janela:", windows.shape[2])

# Visualizando uma das janelas segmentadas
plt.figure(figsize=(12, 4))
plt.plot(windows[0][0])
plt.title("Exemplo de uma janela segmentada do sinal EEG")
plt.show()


# calcula a média, o desvio padrão, o valor máximo e o valor mínimo de cada canal em cada janela,
#  organizando os resultados em uma matriz para análise pelo Machine Learning.
features = []

for window in windows:
    feat = []
    feat.extend(window.mean(axis=1))
    feat.extend(window.std(axis=1))
    feat.extend(window.max(axis=1))
    feat.extend(window.min(axis=1))
    features.append(feat)

#Diferencia crise e sem crise, criando um vetor de rótulos (labels) para cada janela, onde 1 indica a presença de uma crise e 0 indica ausência.

X = np.array(features)
print(X.shape)

# lista onde vamos guardar o rótulo de cada janela
labels = []

# percorre o sinal da mesma forma que criamos as janelas
for start in range(0, data_filtrada.shape[1] - window_size, step):

    end = start + window_size  # fim da janela

    # converte índice -> tempo (segundos)
    start_sec = start / sfreq
    end_sec = end / sfreq

    label = 0  # assume que é normal

    # verifica se a janela encosta em algum intervalo de crise
    for seizure_start, seizure_end in seizure_intervals_sec:

        overlap = (start_sec < seizure_end) and (end_sec > seizure_start)

        if overlap:
            label = 1  # marca como crise
            break

    labels.append(label)  # salva o rótulo da janela

# transforma em array
y = np.array(labels)

# resumo
print("Janelas totais:", len(y))
print("Janelas com crise:", y.sum())
print("Janelas normais:", (y == 0).sum())

# Divisão dos dados em conjuntos de treinamento e teste 
# Modelo Árvore de decisões (quase um if e else)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2, #80% dados de treinamento e 20% de teste
    random_state=42 # aleatoriedade controlada
)
# Aprendizagem supervisionada: Treinando o modelo de árvore de decisão com os dados de treinamento

from sklearn.tree import DecisionTreeClassifier

modelo_arvore = DecisionTreeClassifier(random_state=42)

modelo_arvore.fit(X_train, y_train)

# Avaliação do modelo: Testando o modelo com os dados de teste e calculando a acurácia

from sklearn.metrics import accuracy_score

# O modelo faz previsões em dados que ele nunca viu (teste)
y_pred = modelo_arvore.predict(X_test)

# comparando algumas previsões com o valor real
print("Comparação entre valor real e previsto:")
for i in range(10):
    print(f"Real: {y_test[i]} | Previsto: {y_pred[i]}")

# calculando a acurácia (quantos ele acertou no total)
acc = accuracy_score(y_test, y_pred)

print("\nAcurácia do modelo árvore de decisão:", acc)

# Plotando o sinal de EEG com as regiões detectadas como atividade anômala

import matplotlib.pyplot as plt

# sinal de um canal para visualização
signal = data_filtrada[0]

plt.figure(figsize=(14, 4))
plt.plot(signal, color='gray', alpha=0.6)

# desenhando janelas classificadas
for i, pred in enumerate(y_pred):

    start = i * step
    end = start + window_size

    if pred == 1:  # classe anômala
        plt.axvspan(start, end, color='red', alpha=0.3)

plt.title("Sinal de EEG com regiões detectadas como atividade anômala")
plt.xlabel("Tempo (amostras)")
plt.ylabel("Amplitude")

plt.show()

# Testando o modelo com uma amostra específica do conjunto de teste

amostra = X_test[0].reshape(1, -1)

pred = modelo_arvore.predict(amostra)[0]

print("Predição da amostra:", pred)

# Treinando um modelo de rede neural (MLP) para comparação com a árvore de decisão

from sklearn.neural_network import MLPClassifier

modelo_mlp = MLPClassifier(
    hidden_layer_sizes=(64,32), # duas camadas ocultas com 64 e 32 neurônios
    activation='relu', # função de ativação ReLU
    max_iter=300, # número máximo de iterações
    random_state=42 # aleatoriedade controlada
)

modelo_mlp.fit(X_train, y_train) #modelo_mlp.fit onde o aprendizado da rede neural acontece

# Avaliação do modelo de rede neural: Testando o modelo com os dados de teste e calculando a acurácia

y_pred_mlp = modelo_mlp.predict(X_test)

print("Comparação entre valor real e previsto (Rede Neural):")
for i in range(10):
    print(f"Real: {y_test[i]} | Previsto: {y_pred_mlp[i]}")

acc_mlp = accuracy_score(y_test, y_pred_mlp)

print("\nAcurácia da rede neural:", acc_mlp)

X_dl = windows.transpose(0, 2, 1)  # reorganizando para (janelas, pontos/tempo, canais)
X_dl.shape

# Testando o modelo de rede neural com uma amostra específica do conjunto de teste para classificação de crises epilépticas

indice = 0

amostra_features = X_test[indice].reshape(1, -1)
pred_final = modelo_mlp.predict(amostra_features)[0]

print("Classe prevista:", pred_final)

# Calculando estatísticas da amostra selecionada do conjunto de teste

media_amostra = float(np.mean(X_test[indice]))
desvio_amostra = float(np.std(X_test[indice]))
max_amostra = float(np.max(X_test[indice]))
min_amostra = float(np.min(X_test[indice]))

print(media_amostra, desvio_amostra, max_amostra, min_amostra)


from openai import OpenAI
import os
api_key = os.getenv("OPENAI_API_KEY")
prompt = f"""
Um modelo de inteligência artificial analisou um trecho de EEG.
Resumo da amostra:
- média: {media_amostra:.6f}
- desvio padrão: {desvio_amostra:.6f}
- valor máximo: {max_amostra:.6f}
- valor mínimo: {min_amostra:.6f}

Classe prevista: {pred_final}

Explique de forma simples o que isso significa.
"""

response = client.responses.create(
    model="gpt-4.1-mini",
    input=prompt,
)

explicacao = response.output_text

print("\nExplicação do modelo de IA:\n")
print(explicacao)