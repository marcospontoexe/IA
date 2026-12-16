import matplotlib.pyplot as plt
import numpy as np

# Segmentação por energia com os parâmetros do TCC (anexos B e C do PDF)
QUADRO = 3200               # amostras em cada quadro de energia
PASSO = 800                 # um quadro a cada 800 amostras
A = 0.07                    # limiar inferior: 7% da energia máxima, como no código dos anexos
                            # (o texto da seção 3.3.3 fala em 0,7%)
AMOSTRAS_CONSECUTIVAS = 10  # quadros de silêncio seguidos que marcam o início da fala
TAMANHO = 17600             # 1,1 s a 16 kHz


def segmentarAudio(audio, mostrar=False):
    """
    Essa função segmenta um áudio, separando a região de fala da região de silêncio.
    :param audio: Áudio a ser tratado.
    :param mostrar: se for True, abre os gráficos da energia e da segmentação.
    :return: Áudio sem a região de silêncio, com 1,1 segundo de duração (menos, se a fala
             começar perto do fim da gravação).
    """
    x = audio

    # Calcula a energia contida no vetor x
    energy = np.zeros((len(x) - QUADRO) // PASSO)  # tamanho do vetor energia (36 quadros para 2 s)
    for i in range(len(energy)):
        quadro = x[i*PASSO:i*PASSO + QUADRO]
        energy[i] = np.sum(quadro * quadro)  # somatório das amostras ao quadrado, dentro do quadro

    iMax = np.argmax(energy)  # quadro onde foi encontrado o maior valor de energia
    vMax = energy[iMax]       # maior valor de energia entre os quadros
    lim_inferior = A * vMax   # limiar inferior de energia

    # Varre o sinal do pico de energia até o início do áudio. Para garantir que os vales contidos na
    # região falada não sejam considerados como silêncio, são exigidos 10 quadros SEGUIDOS abaixo do limiar.
    start = 0
    energia_menor = 0
    for i in range(iMax, 0, -1):
        if (energy[i] >= lim_inferior):  # região falada
            energia_menor = 0
            if (i == 1):
                start = 0
        else:                            # região de silêncio
            if (energia_menor == 0):
                start = i * PASSO + QUADRO  # marca o início da segmentação
            energia_menor += 1
            if (energia_menor == AMOSTRAS_CONSECUTIVAS):
                break

    stop = min(start + TAMANHO, len(x))  # marca o final da segmentação
    z = np.array(x[start:stop])          # vetor com o áudio segmentado, só com a região falada

    if mostrar:
        y = np.zeros(len(x))  # áudio original com a região de silêncio zerada
        y[start:stop] = z
        for n, sinal in enumerate([energy, x, y, z]):
            plt.subplot(4, 1, n + 1)
            plt.plot(sinal)
        plt.show()

    return z
