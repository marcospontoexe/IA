'''
Treina a rede neural do JARBAS com os parâmetros do TCC (anexo D e seção 4.3 do PDF) e grava o model.xml.

Uso: python treino.py
Lê o treino.csv e o teste.csv desta pasta, gerados pelo mfcc.py.
'''
import os
import random
import sys

diretorio_atual = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(diretorio_atual))
import compat_pybrain  # precisa vir antes do pybrain

from pybrain.tools.shortcuts import buildNetwork
from pybrain.datasets import SupervisedDataSet
from pybrain.supervised.trainers import BackpropTrainer
from pybrain.structure.modules import SoftmaxLayer
from pybrain.tools.customxml import NetworkWriter  # pybrain v0.3.3 (pip install https://github.com/pybrain/pybrain/archive/0.3.3.zip)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

seed = 143
np.random.seed(seed)  # sorteio dos pesos iniciais
random.seed(seed)     # ordem dos áudios em cada época (o PyBrain usa o random do Python)

nInputs = 130         # camada de entrada: 10 quadros x 13 componentes cepstrais
hidden_layers = 36    # camada oculta: raiz quadrada de (130 x 10)
nOutputs = 10         # camada de saída: um neurônio por comando
taxa = 0.005          # taxa de aprendizagem da figura 26, a do acerto de 93% (no anexo D ela é 0,008)
momentum = 0.06
epocas = 180          # o laço vai de 1 a 179, como no anexo D


def lerCsv(arquivo):
    """Devolve as entradas, normalizadas entre -1 e 1 pelo maior valor do arquivo, e as saídas esperadas."""
    df = pd.read_csv(os.path.join(diretorio_atual, arquivo), header=None, sep=';')
    X = df.iloc[:, 0:nInputs].values
    y = df.iloc[:, nInputs:(nInputs+nOutputs)].values
    return X / float(np.max(np.abs(X))), y


def matrizConfusao(rede, X, y):
    """Linhas: comando dito. Colunas: comando entendido pela rede."""
    matriz = np.zeros((nOutputs, nOutputs), dtype=int)
    for i in range(len(X)):
        matriz[np.argmax(y[i])][np.argmax(rede.activate(X[i]))] += 1
    return matriz


# importação dos dados CSV
X_train, y_train = lerCsv('treino.csv')
X_teste, y_teste = lerCsv('teste.csv')

# construção da rede neural: camada oculta sigmoide (padrão do PyBrain) e saída softmax
rede = buildNetwork(nInputs, hidden_layers, nOutputs, bias=True, outclass=SoftmaxLayer)
base = SupervisedDataSet(nInputs, nOutputs)
for i in range(len(X_train)):
    base.addSample(X_train[i], y_train[i])

# treinamento da rede neural pelo método backpropagation
treinamento = BackpropTrainer(rede, dataset=base, learningrate=taxa, momentum=momentum, batchlearning=False)
curva = []
for i in range(1, epocas):
    erro = treinamento.train()
    curva.append(erro)
    print("Erro " + str(i) + ": %s" % erro)

# gera o arquivo XML com os pesos; o jarbas.py usa uma cópia dele, na pasta Jarbas
NetworkWriter.writeToFile(rede, os.path.join(diretorio_atual, 'model.xml'))

for nome, X, y in (('treino', X_train, y_train), ('teste', X_teste, y_teste)):
    matriz = matrizConfusao(rede, X, y)
    print(f'matriz confusao de {nome}:')
    print(matriz)
    print(f'acerto no {nome}: {matriz.trace()} de {matriz.sum()} ({100 * matriz.trace() / matriz.sum():.1f}%)')

# mostra a curva do erro em cada época
plt.plot(range(1, epocas), curva)
plt.xlabel('época')
plt.ylabel('erro')
plt.show()
