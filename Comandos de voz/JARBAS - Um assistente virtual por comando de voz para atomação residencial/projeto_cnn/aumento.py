"""Aumento de dados (data augmentation) para os recortes de treino.

Só é aplicado DEPOIS de separar treino, validação e teste, e só no treino. No TCC o
aumento foi feito antes da separação, e cópias do mesmo áudio caíram no treino e no
teste, o que inflou a acurácia.

Transformações (cada cópia sorteia algumas):
- velocidade ±10 % (muda duração e tom, como o Pysox do TCC);
- deslocamento no tempo de até ±80 ms (tolerância a erros do VAD);
- reverberação sintética (sala com tempo de reverberação de 0,2 a 0,7 s);
- ruído de fundo (pedaços sem fala das próprias gravações de treino, ruído colorido
  ou, se houver, o ruído da casa gravado em `ruidos/`), com relação sinal-ruído de 5 a 25 dB;
- ganho de ±6 dB.
"""
from fractions import Fraction

import numpy as np
from scipy.signal import fftconvolve, resample_poly

from config import FS, PROPORCAO_RUIDOS


def ajustar(x, n):
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def mudar_velocidade(x, fator):
    """fator > 1 acelera (fala mais curta e mais aguda)."""
    f = Fraction(1 / fator).limit_denominator(50)
    y = resample_poly(x, f.numerator, f.denominator).astype(np.float32)
    return ajustar(y, len(x))


def deslocar(x, n):
    """Atrasa (n > 0) ou adianta (n < 0) o áudio, completando com zeros."""
    y = np.zeros_like(x)
    if n >= 0:
        y[n:] = x[:len(x) - n]
    else:
        y[:n] = x[-n:]
    return y


def resposta_de_sala(rng, rt60):
    """Resposta ao impulso sintética: som direto seguido de reflexões que decaem 60 dB em rt60 s."""
    n = int(rt60 * FS)
    t = np.arange(n) / FS
    h = rng.normal(0, 1, n) * np.exp(-6.9 * t / rt60)
    h[0] = 0.0
    h *= 0.5 / np.sqrt(np.sum(h ** 2))
    h[0] = 1.0
    return h


def reverberar(x, rng):
    y = fftconvolve(x, resposta_de_sala(rng, rng.uniform(0.2, 0.7)))[:len(x)]
    return (y * (np.std(x) / (np.std(y) + 1e-9))).astype(np.float32)


def ruido_colorido(n, rng):
    """Ruído branco, rosa ou marrom (o espectro cai com 1/f^beta)."""
    beta = rng.choice([0.0, 1.0, 2.0])
    espectro = np.fft.rfft(rng.normal(0, 1, n))
    f = np.arange(len(espectro)); f[0] = 1
    y = np.fft.irfft(espectro / f ** (beta / 2), n)
    return (y / (np.std(y) + 1e-9)).astype(np.float32)


def pedaco(r, n, rng):
    """n amostras seguidas de r, a partir de um ponto sorteado (r é repetido se for curto)."""
    if len(r) < n:
        r = np.tile(r, n // max(len(r), 1) + 1)
    ini = rng.integers(0, len(r) - n + 1)
    return r[ini: ini + n]


class RuidosDaCasa:
    """Gravações da pasta `ruidos/` (feitas com o gravar_ruido.py), usadas só no treino.

    Uma fração fixa dos sorteios (PROPORCAO_RUIDOS) usa a pasta, seja qual for o número de
    arquivos, e todos os arquivos têm a mesma chance. O sorteio é próprio, separado do `rng`
    do preparar_dados.py: pôr ou tirar arquivos muda só o ruído do treino. A validação e o teste
    continuam idênticos, e dá para comparar o acerto com e sem a pasta.
    """

    def __init__(self, audios, semente):
        self.audios = audios
        self.rng = np.random.default_rng([semente, 1])

    def sortear(self, n):
        """Pedaço de n amostras de um dos arquivos, ou None quando o sorteio não cai na pasta."""
        if not self.audios or self.rng.random() >= PROPORCAO_RUIDOS:
            return None
        return pedaco(self.audios[self.rng.integers(len(self.audios))], n, self.rng)


def trecho_de_ruido(n, rng, banco_ruidos, da_casa=None):
    """Pedaço de n amostras de ruído: da casa (RuidosDaCasa), se for sorteado; senão, de um
    trecho sem fala do banco ou ruído colorido."""
    if banco_ruidos and rng.random() < 0.6:
        ruido = pedaco(banco_ruidos[rng.integers(len(banco_ruidos))], n, rng)
    else:
        ruido = ruido_colorido(n, rng)
    # o sorteio acima é feito sempre, para o `rng` seguir igual com e sem a pasta ruidos/
    ruido_da_casa = da_casa.sortear(n) if da_casa else None
    return ruido if ruido_da_casa is None else ruido_da_casa


def somar_ruido(x, ruido, snr_db):
    p_sinal = np.mean(x ** 2) + 1e-12
    p_ruido = np.mean(ruido ** 2) + 1e-12
    return (x + ruido * np.sqrt(p_sinal / (p_ruido * 10 ** (snr_db / 10)))).astype(np.float32)


def aumentar(x, rng, banco_ruidos, da_casa=None):
    """Uma cópia transformada do recorte x (mesmo tamanho)."""
    y = np.asarray(x, dtype=np.float32).copy()
    if rng.random() < 0.5:
        y = mudar_velocidade(y, rng.uniform(0.9, 1.1))
    if rng.random() < 0.5:
        y = deslocar(y, int(rng.uniform(-0.08, 0.08) * FS))
    if rng.random() < 0.5:
        y = reverberar(y, rng)
    if rng.random() < 0.8:
        y = somar_ruido(y, trecho_de_ruido(len(y), rng, banco_ruidos, da_casa), rng.uniform(5, 25))
    y = y * 10 ** (rng.uniform(-6, 6) / 20)
    return np.clip(y, -1.0, 1.0).astype(np.float32)
