"""Leitura e gravação de .wav e acesso ao microfone (sounddevice), no Windows e no Ubuntu.

Tudo no projeto usa áudio mono, 16 kHz. Se o microfone não aceitar 16 kHz, grava na
taxa nativa dele e converte para 16 kHz.
"""
import queue
import warnings
import wave
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from config import FS


def ler_wav(caminho):
    """Lê um .wav como float32 mono em [-1, 1]. Devolve (audio, problema); audio é None se houver defeito."""
    try:
        with wave.open(str(caminho)) as w:
            declarado = w.getnframes()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # o scipy avisa quando o arquivo está truncado
            fs, x = wavfile.read(caminho)
    except Exception as erro:                    # arquivo que nem abre
        return None, f"não abre ({erro})"
    if x.ndim == 2:
        x = x.mean(axis=1)
    if len(x) < declarado:
        return None, f"truncado ({len(x)} de {declarado} amostras)"
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    x = x.astype(np.float32)
    if fs != FS:
        x = converter_taxa(x, fs)
    return x, None


def salvar_wav(caminho, audio):
    """Grava float em [-1, 1] como .wav mono, 16 kHz, 16 bits."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(caminho, FS, (np.clip(audio, -1, 1) * 32767).astype(np.int16))


def converter_taxa(x, fs_origem):
    g = gcd(int(fs_origem), FS)
    return resample_poly(x, FS // g, int(fs_origem) // g).astype(np.float32)


SEM_MICROFONE = ("Nenhum microfone encontrado. Conecte ou ative um microfone (no Windows: Configurações > "
                 "Sistema > Som > Entrada; no Ubuntu: Configurações > Som) ou escolha um com --dispositivo N "
                 "(veja os números com --listar-dispositivos).")


def taxa_do_microfone(dispositivo=None):
    """16 kHz se o microfone aceitar; senão, a taxa padrão dele (o áudio é convertido depois)."""
    import sounddevice as sd
    try:
        info = sd.query_devices(dispositivo, "input")
    except Exception:
        raise SystemExit(SEM_MICROFONE)
    try:
        sd.check_input_settings(device=dispositivo, samplerate=FS, channels=1, dtype="float32")
        return FS
    except Exception:
        return int(info["default_samplerate"])


def listar_dispositivos():
    import sounddevice as sd
    print(sd.query_devices())
    print("\nUse o número da linha em --dispositivo. O microfone padrão está marcado com '>'.")


def gravar(segundos, dispositivo=None):
    """Grava `segundos` de áudio do microfone e devolve float32 mono a 16 kHz."""
    import sounddevice as sd
    taxa = taxa_do_microfone(dispositivo)
    x = sd.rec(int(segundos * taxa), samplerate=taxa, channels=1, dtype="float32", device=dispositivo)
    sd.wait()
    x = x[:, 0]
    return x if taxa == FS else converter_taxa(x, taxa)


def blocos_do_microfone(dispositivo=None, bloco=512):
    """Gerador infinito de blocos de `bloco` amostras (16 kHz, mono) vindos do microfone."""
    import sounddevice as sd
    taxa = taxa_do_microfone(dispositivo)
    fila = queue.Queue()
    pendente = np.zeros(0, dtype=np.float32)

    def ao_receber(dados, n, tempo, status):     # roda numa thread do sounddevice
        fila.put(dados[:, 0].copy())

    with sd.InputStream(samplerate=taxa, channels=1, dtype="float32", device=dispositivo,
                        blocksize=int(bloco * taxa / FS), callback=ao_receber):
        while True:
            dados = fila.get()
            if taxa != FS:
                dados = converter_taxa(dados, taxa)
            pendente = np.concatenate([pendente, dados])
            while len(pendente) >= bloco:
                yield pendente[:bloco]
                pendente = pendente[bloco:]


def blocos_de_arquivo(audio, bloco=512, silencio_final=1.5):
    """Entrega um áudio em blocos, como se viesse do microfone (para testar o jarbas.py)."""
    extra = np.random.default_rng(1).normal(0, 1e-4, int(silencio_final * FS)).astype(np.float32)
    x = np.concatenate([audio.astype(np.float32), extra])
    x = np.pad(x, (0, (-len(x)) % bloco))
    for i in range(0, len(x), bloco):
        yield x[i: i + bloco]
