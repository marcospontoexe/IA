"""Módulo único de atributos: o ÚNICO lugar onde o áudio vira números.

O mfcc.py (que monta os CSVs de treino) e o jarbas.py (que roda com o microfone)
chamam as mesmas funções daqui. Assim a rede recebe na execução exatamente o mesmo
tipo de entrada que viu no treino. No TCC esse cálculo estava copiado em vários
scripts e as cópias divergiam (taxa de amostragem, faixa de frequências, normalização).

Etapas de `extrair_mfcc`:
1. ajusta o trecho para 1,1 s;
2. soma um ruído fixo muito fraco (evita log(0) em trechos de silêncio digital);
3. pré-ênfase (realça as frequências altas, atenuadas na fala);
4. divide em quadros de 25 ms com passo de 10 ms e aplica a janela de Hamming;
5. calcula o espectro de potência de cada quadro (FFT);
6. passa o espectro por 26 filtros triangulares na escala Mel (imitam a cóclea);
7. tira o logaritmo (o ouvido percebe intensidade em escala logarítmica);
8. aplica a DCT e guarda 13 coeficientes (o 1º vira o log da energia do quadro);
9. subtrai a média de cada coeficiente no trecho (CMN), o que reduz o efeito
   do volume e da coloração do microfone.
"""
import numpy as np
from scipy.fft import dct

from config import DURACAO_RECORTE, FS

N_AMOSTRAS = int(round(FS * DURACAO_RECORTE))   # 17600 amostras
JANELA = int(round(0.025 * FS))                  # 400 amostras = 25 ms
PASSO = int(round(0.010 * FS))                   # 160 amostras = 10 ms
NFFT = 512
N_FILTROS = 26
N_MFCC = 13
FREQ_MIN, FREQ_MAX = 50.0, FS / 2
PRE_ENFASE = 0.97
N_QUADROS = 1 + (N_AMOSTRAS - JANELA) // PASSO   # 108 quadros
N_ATRIBUTOS = N_QUADROS * N_MFCC                 # 1404 números por áudio

# Gravado junto com o modelo; o jarbas.py confere se é igual antes de usar a rede.
CONFIG = {"fs": FS, "n_amostras": N_AMOSTRAS, "janela": JANELA, "passo": PASSO, "nfft": NFFT,
          "n_filtros": N_FILTROS, "n_mfcc": N_MFCC, "freq_min": FREQ_MIN, "freq_max": FREQ_MAX,
          "pre_enfase": PRE_ENFASE, "cmn": True}

_RUIDO_FIXO = np.random.default_rng(0).normal(0.0, 1e-5, N_AMOSTRAS).astype(np.float32)


def hz_para_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_para_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def banco_de_filtros_mel():
    """Matriz (N_FILTROS, NFFT//2+1) com os filtros triangulares igualmente espaçados em Mel."""
    mels = np.linspace(hz_para_mel(FREQ_MIN), hz_para_mel(FREQ_MAX), N_FILTROS + 2)
    bins = np.floor((NFFT + 1) * mel_para_hz(mels) / FS).astype(int)
    filtros = np.zeros((N_FILTROS, NFFT // 2 + 1))
    for j in range(N_FILTROS):
        esq, centro, dir_ = bins[j], bins[j + 1], bins[j + 2]
        for i in range(esq, centro):
            filtros[j, i] = (i - esq) / (centro - esq)
        for i in range(centro, dir_):
            filtros[j, i] = (dir_ - i) / (dir_ - centro)
    return filtros


_FILTROS = banco_de_filtros_mel()
_HAMMING = np.hamming(JANELA)


def ajustar_tamanho(audio, n=N_AMOSTRAS):
    """Corta ou completa com zeros para ter exatamente n amostras."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) >= n:
        return audio[:n]
    return np.pad(audio, (0, n - len(audio)))


def pre_enfase(x, coef=PRE_ENFASE):
    return np.append(x[0], x[1:] - coef * x[:-1])


def dividir_em_quadros(x):
    """(N_QUADROS, JANELA): quadros de 25 ms, um a cada 10 ms, já com a janela de Hamming."""
    indices = np.arange(JANELA)[None, :] + PASSO * np.arange(N_QUADROS)[:, None]
    return x[indices] * _HAMMING


def espectro_de_potencia(quadros):
    return np.abs(np.fft.rfft(quadros, NFFT)) ** 2 / NFFT


def etapas(audio):
    """Calcula o MFCC e devolve também as etapas intermediárias (usado pelo notebook)."""
    sinal = ajustar_tamanho(audio) + _RUIDO_FIXO
    enfatizado = pre_enfase(sinal)
    quadros = dividir_em_quadros(enfatizado)
    potencia = espectro_de_potencia(quadros)
    energia = np.maximum(potencia.sum(axis=1), np.finfo(float).eps)
    log_mel = np.log(np.maximum(potencia @ _FILTROS.T, np.finfo(float).eps))
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    mfcc[:, 0] = np.log(energia)          # 1º coeficiente = log da energia do quadro
    mfcc -= mfcc.mean(axis=0)             # CMN: tira a média de cada coeficiente
    return {"sinal": sinal, "pre_enfase": enfatizado, "quadros": quadros, "potencia": potencia,
            "log_mel": log_mel, "mfcc": mfcc.astype(np.float32)}


def extrair_mfcc(audio):
    """Recorte de áudio (float, 16 kHz) -> matriz (N_QUADROS, N_MFCC) de coeficientes."""
    return etapas(audio)["mfcc"]


def vetor_de_atributos(audio):
    """Entrada da MLP: a matriz de MFCC achatada num vetor de N_ATRIBUTOS números."""
    return extrair_mfcc(audio).reshape(-1)
