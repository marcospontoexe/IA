'''
Programa final do JARBAS, com os parâmetros do TCC (anexo E do PDF). Roda na Orange Pi Lite, com Linux.

Precisa do model.xml nesta pasta (gerado pelo treino.py), do broker mosquitto e das bibliotecas pyalsaaudio,
python_speech_features e pybrain. Rode de dentro desta pasta: python3 jarbas.py

O programa impresso no anexo E para com erro, porque a variável "indice" nunca recebe valor e a função abs()
é aplicada a uma lista. Os dois erros estão corrigidos aqui. A outra diferença é a frequência máxima dos filtros
(freq_maxima, abaixo); o resto segue o anexo.
'''
import os
import sys
import time

import alsaaudio
import numpy as np
from python_speech_features import mfcc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import compat_pybrain  # precisa vir antes do pybrain
from pybrain.tools.customxml import NetworkReader

nInputs = 130       # camada de entrada da rede
limiar = 0.01       # energia que faz o microfone começar a gravar (seção 4.4: 0.005 em casa, 0.08 com muito ruído)
periodo = 70        # amostras lidas do microfone de cada vez
fs = 16000          # frequência de amostragem
chunks = 10         # quadros em que o áudio é dividido
freq_maxima = 8000  # frequência mais alta dos filtros do MFCC. Tem que ser a mesma do treino: o mfcc.py (anexo C) usa
                    # 8 kHz. O anexo E usa 4 kHz e, com os áudios atuais, isso derruba o acerto de 61% para 20%
broker = '192.168.43.142'  # endereço do broker MQTT: troque pelo IP da sua placa
topico = 'jarbas'
labels = ['jarbas', 'ligue', 'desligue', 'musica', 'sala', 'quarto', 'cozinha', 'ar-condicionado', 'tv', 'cafe']

AZUL, VERMELHO, VERDE = 9, 10, 20  # pinos do led RGB

# importação do arquivo XML gerado pelo treino da rede neural
net = NetworkReader.readFrom('model.xml')


def led(pino, valor):
    os.system(f'echo {valor} > /sys/class/gpio/gpio{pino}/value')


def leds(azul, vermelho, verde):
    led(AZUL, azul)
    led(VERMELHO, vermelho)
    led(VERDE, verde)


def piscar(pino, valores, intervalo):
    for valor in valores:
        led(pino, valor)
        time.sleep(intervalo)


def nao_entendi():
    leds(0, 0, 0)
    piscar(VERMELHO, [1, 0, 1], .03)
    print('Não entendi, repita por favor!')


def gravar(arquivo):
    """Espera um som com energia acima do limiar e grava 1,1 segundo no arquivo."""
    # interface de áudio para leitura (1 canal, fs: 16 kHz, 32 bits em float)
    inp = alsaaudio.PCM(alsaaudio.PCM_CAPTURE, alsaaudio.PCM_NONBLOCK)
    inp.setchannels(1)
    inp.setrate(fs)
    inp.setformat(alsaaudio.PCM_FORMAT_FLOAT_LE)
    inp.setperiodsize(periodo)
    total_size = fs * 1.1
    grava = False
    with open(arquivo, 'wb') as f:
        while total_size > 0:
            length, data = inp.read()
            if (length > 0):
                v = np.frombuffer(data, dtype=np.float32)
                energy = np.dot(v, v) / float(len(v))  # energia do quadro
                if (energy > limiar):
                    grava = True
                if (grava):
                    f.write(data)
                    total_size = total_size - length


def reconhecer(arquivo):
    """Passa o áudio gravado pela rede e devolve o comando entendido."""
    xi = np.fromfile(arquivo, dtype=np.float32)
    x = np.append(xi[0], xi[1:] - 0.97 * xi[:-1])  # filtro de pré-ênfase
    x_norm = x / float(np.max(np.abs(x)))          # normalização do áudio, entre -1 e 1
    tempo_total = float(len(x_norm)) / fs
    mfcc_feat = mfcc(x_norm, fs, winlen=tempo_total/chunks, winstep=tempo_total/chunks, numcep=13, nfilt=26,
                     nfft=16384, lowfreq=50, highfreq=freq_maxima, preemph=0, appendEnergy=True, winfunc=np.hamming)
    X = np.reshape(mfcc_feat[:chunks], nInputs)
    X = X / float(np.max(np.abs(X)))               # normalização das componentes cepstrais
    return labels[np.argmax(net.activate(X))]


def preparar():
    os.system('sudo service mosquitto restart')      # inicia o broker MQTT
    os.system('sudo chmod 777 -R /sys/class/gpio/')  # permissão para acessar a pasta gpio
    for pino in (AZUL, VERMELHO, VERDE):
        os.system(f'echo {pino} > /sys/class/gpio/export')
        os.system(f'sudo chmod 777 -R /sys/class/gpio/gpio{pino}')
        os.system(f'echo out > /sys/class/gpio/gpio{pino}/direction')
    leds(0, 0, 0)


def main():
    preparar()
    while (True):
        # hibernando: led azul. Só acorda com o comando "Jarbas"
        leds(1, 0, 0)
        print('Hibernando...')
        gravar('tmp.bin')
        leds(1, 1, 1)  # led branco: processando
        if (reconhecer('tmp.bin') != 'jarbas'):
            nao_entendi()
            continue

        # acordado: led verde. O primeiro comando é o aparelho; o segundo é "ligue" ou "desligue"
        leds(0, 0, 1)
        print('Diga o aparelho')
        gravar('tmp.bin')
        piscar(VERDE, [1, 0, 1, 0, 1], .05)
        print('Diga "ligue" ou "desligue"')
        gravar('tmp2.bin')
        leds(1, 1, 1)
        comando1 = reconhecer('tmp.bin')
        comando2 = reconhecer('tmp2.bin')
        if (comando2 == 'ligue' or comando2 == 'desligue'):
            print(f'{comando1}_{comando2}')
            os.system(f'mosquitto_pub -h {broker} -t {topico} -m {comando1}_{comando2}')
        else:
            nao_entendi()


if __name__ == '__main__':
    main()
