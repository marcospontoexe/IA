'''
Extrai as componentes cepstrais (MFCC) do banco de áudios e gera os arquivos treino.csv e teste.csv,
com os parâmetros do TCC (anexo C do PDF).

Uso: python mfcc.py
Os dois arquivos são gravados nesta pasta e copiados para a pasta rna_treino, onde o treino.py os lê.
'''
import csv
import os
import shutil

import numpy as np
import scipy.io.wavfile as wav
# (pip install python_speech_features==0.6)
from python_speech_features import mfcc

from segmentador import segmentarAudio

comandos = ['10-Jarbas', '11-Ligue', '12-Desligue', '13-Música', '14-Sala',
            '15-Quarto', '16-Cozinha', '17-Ar-Condicionado', '18-TV', '19-Café']

# Números dos arquivos de cada pasta usados em cada conjunto. Na figura 26 do TCC, cada comando tem
# 108 áudios de treino e 10 de teste, sem o aumento de dados feito com o Sox.
faixaTreino = range(1, 109)    # 1.wav a 108.wav
faixaTeste = range(109, 119)   # 109.wav a 118.wav
# A pasta do comando "Jarbas" só tem 60 áudios hoje. Os arquivos 49 e 50 ficam de fora porque cada
# voluntário gravou três vezes seguidas, e o 49, o 50 e o 51 são da mesma pessoa.
faixaTreinoJarbas = range(1, 49)
faixaTesteJarbas = range(51, 61)
defeituosos = ['18-TV/76.wav']  # arquivo truncado: só tem 4074 das 32000 amostras

estalo = 50                    # a gravação feita pela orange pi causa um estalo no começo do áudio
chunks = 10                    # quantidade de quadros em que o áudio segmentado é dividido
quantidadeCoeficienteMFCC = 13  # componentes cepstrais de cada quadro

diretorio_atual = os.path.dirname(os.path.realpath(__file__))  # pasta deste script
diretorio_pai = os.path.dirname(diretorio_atual)               # projeto_tcc(back_up)
pasta = os.path.join(os.path.dirname(diretorio_pai), "dataset")  # banco de áudios, com uma pasta por comando


def extrairComponentes(audio):
    """Lê um arquivo .wav e devolve as 130 componentes cepstrais (10 quadros x 13 coeficientes)."""
    [fs, xi] = wav.read(audio)
    xi = xi / 32768.0   # normalização do áudio de 16 bits: a amplitude fica entre -1 e 1
    xi[0:estalo] = 0    # zera as primeiras 50 amostras do áudio
    x = np.append(xi[0], xi[1:] - 0.97 * xi[:-1])  # filtro de pré-ênfase

    z = segmentarAudio(x)                  # só a região falada
    z_norm = z / float(np.max(np.abs(z)))  # normalização do áudio segmentado, entre -1 e 1

    tempo_total = float(len(z_norm)) / fs
    mfcc_feat = mfcc(z_norm, fs, winlen=tempo_total/chunks, winstep=tempo_total/chunks,
                     numcep=quantidadeCoeficienteMFCC, nfilt=26, nfft=16384, lowfreq=50, preemph=0,
                     appendEnergy=True, winfunc=np.hamming)
    # As componentes não são normalizadas aqui. Isso é feito no treino.py, com o valor máximo do arquivo inteiro.
    return mfcc_feat[:chunks].reshape(-1)  # matriz de 10x13 em um vetor de 130 valores


def gerarCsv(arquivo, faixa, faixaJarbas):
    """Grava uma linha por áudio: as 130 componentes e, em seguida, 10 colunas com o comando certo em 1."""
    caminho = os.path.join(diretorio_atual, arquivo)
    quantidade = 0
    with open(caminho, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=';')
        for indice, comando in enumerate(comandos):
            rotulo = [0] * len(comandos)
            rotulo[indice] = 1
            for numero in (faixaJarbas if comando == '10-Jarbas' else faixa):
                if f'{comando}/{numero}.wav' in defeituosos:
                    continue
                componentes = extrairComponentes(os.path.join(pasta, comando, f'{numero}.wav'))
                writer.writerow(list(componentes) + rotulo)
                quantidade += 1
    shutil.copy(caminho, os.path.join(diretorio_pai, "rna_treino", arquivo))
    print(f"{arquivo} gravado com {quantidade} áudios")


if __name__ == "__main__":
    gerarCsv("treino.csv", faixaTreino, faixaTreinoJarbas)
    gerarCsv("teste.csv", faixaTeste, faixaTesteJarbas)
