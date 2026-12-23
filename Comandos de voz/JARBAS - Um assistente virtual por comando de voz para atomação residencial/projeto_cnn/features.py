"""Módulo único de atributos: o ÚNICO lugar onde o áudio vira números.

O preparar_dados.py (que monta os conjuntos de treino) e o jarbas.py (que roda com o
microfone) chamam a mesma função daqui, `extrair_log_mel`. Assim a rede recebe na execução
exatamente o mesmo tipo de entrada que viu no treino.

Etapas:
1. ajusta o trecho para 1,1 s;
2. soma um ruído fixo muito fraco (evita log(0) em trechos de silêncio digital);
3. pré-ênfase (realça as frequências altas, atenuadas na fala);
4. divide em quadros de 25 ms com passo de 10 ms e aplica a janela de Hamming;
5. calcula o espectro de potência de cada quadro (FFT);
6. passa o espectro por 40 filtros triangulares na escala Mel (imitam a cóclea);
7. tira o logaritmo (o ouvido percebe intensidade em escala logarítmica);
8. subtrai a média de cada faixa no trecho (CMN), o que reduz o efeito do volume e da
   coloração do microfone.

Até a etapa 7 a conta é a mesma do projeto da MLP, que usa 26 filtros. A diferença está no fim:
o MFCC ainda passa por uma DCT, que mistura as faixas. Aqui a DCT não entra, e a rede recebe o
espectrograma, em que faixas vizinhas são frequências vizinhas.
"""
import numpy as np

from config import DURACAO_RECORTE, FS

N_AMOSTRAS = int(round(FS * DURACAO_RECORTE))   # 17600 amostras
JANELA = int(round(0.025 * FS))                  # 400 amostras = 25 ms
PASSO = int(round(0.010 * FS))                   # 160 amostras = 10 ms
NFFT = 512
N_FAIXAS = 40                                    # faixas de frequência (filtros Mel)
FREQ_MIN, FREQ_MAX = 50.0, FS / 2
PRE_ENFASE = 0.97
N_QUADROS = 1 + (N_AMOSTRAS - JANELA) // PASSO   # 108 quadros

# Gravado junto com o modelo; o jarbas.py confere se é igual antes de usar a rede.
CONFIG = {"entrada": "log-mel", "fs": FS, "n_amostras": N_AMOSTRAS, "janela": JANELA, "passo": PASSO,
          "nfft": NFFT, "n_faixas": N_FAIXAS, "freq_min": FREQ_MIN, "freq_max": FREQ_MAX,
          "pre_enfase": PRE_ENFASE, "cmn": True}

_RUIDO_FIXO = np.random.default_rng(0).normal(0.0, 1e-5, N_AMOSTRAS).astype(np.float32)


def hz_para_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_para_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def banco_de_filtros_mel(n_faixas=N_FAIXAS):
    """Matriz (n_faixas, NFFT//2+1) com os filtros triangulares igualmente espaçados em Mel."""
    mels = np.linspace(hz_para_mel(FREQ_MIN), hz_para_mel(FREQ_MAX), n_faixas + 2)
    bins = np.floor((NFFT + 1) * mel_para_hz(mels) / FS).astype(int)
    filtros = np.zeros((n_faixas, NFFT // 2 + 1))
    for j in range(n_faixas):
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
    """Calcula a entrada da rede e devolve também as etapas intermediárias (usado pelo notebook)."""
    sinal = ajustar_tamanho(audio) + _RUIDO_FIXO
    enfatizado = pre_enfase(sinal)
    potencia = espectro_de_potencia(dividir_em_quadros(enfatizado))
    log_mel = np.log(np.maximum(potencia @ _FILTROS.T, np.finfo(float).eps)).astype(np.float32)
    return {"sinal": sinal, "pre_enfase": enfatizado, "potencia": potencia, "log_mel": log_mel,
            "entrada": log_mel - log_mel.mean(axis=0)}          # CMN: tira a média de cada faixa


def extrair_log_mel(audio):
    """Recorte de áudio (float, 16 kHz) -> entrada da CNN: matriz (N_QUADROS, N_FAIXAS)."""
    return etapas(audio)["entrada"]
