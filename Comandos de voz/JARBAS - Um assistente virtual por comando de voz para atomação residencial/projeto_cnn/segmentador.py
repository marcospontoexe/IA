"""Segmentação: acha onde a fala começa e recorta um trecho de tamanho fixo.

Usa o Silero VAD (detector de voz baseado em rede neural) no lugar do limiar de
energia do TCC, que era sensível a ruído e ao volume do microfone. O recorte é feito
do mesmo jeito no treino e na execução: o trecho começa PRE_GRAVACAO (0,3 s) antes da
fala e dura DURACAO_RECORTE (1,1 s). O preparar_dados.py e o `jarbas.py --wav` usam `recortar_fala`,
que procura a fala no arquivo inteiro. No microfone, o jarbas.py chama `recortar` com o
início marcado pelo VAD em tempo real, sem o ajuste de volume de `trechos_de_fala`.
"""
import warnings

import numpy as np
import torch

from config import DURACAO_RECORTE, FS, PRE_GRAVACAO

N_RECORTE = int(round(FS * DURACAO_RECORTE))
N_PRE = int(round(FS * PRE_GRAVACAO))


def carregar_vad():
    """Carrega o Silero VAD (vem dentro do pacote silero-vad; não precisa de internet).

    Usa a versão ONNX quando o onnxruntime está instalado; senão, a versão TorchScript.
    """
    from silero_vad import load_silero_vad
    try:
        return load_silero_vad(onnx=True)
    except Exception:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return load_silero_vad()


def nivel_para_o_vad(audio):
    """Cópia do áudio com volume ajustado, para uma segunda tentativa do VAD em gravações baixas.

    O nível de referência é o percentil 99 (e não o pico) para não ser enganado pelo
    estalo do início das gravações do TCC. O ganho fica limitado a 30x.
    """
    nivel = float(np.percentile(np.abs(audio), 99)) if len(audio) else 0.0
    return audio * min(0.3 / max(nivel, 1e-5), 30.0)


def _detectar(audio, vad):
    from silero_vad import get_speech_timestamps
    tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    return [(m["start"], m["end"]) for m in get_speech_timestamps(tensor, vad, sampling_rate=FS)]


def trechos_de_fala(audio, vad):
    """Lista de (início, fim), em amostras, dos trechos com fala.

    Se o VAD não achar fala no áudio original (gravação baixa), tenta de novo com o
    volume ajustado. O ajuste não é aplicado sempre porque, nos áudios normais, ele faz o
    VAD confundir ruído com o começo da fala em cerca de 6 % dos casos (medido no banco).
    """
    audio = np.asarray(audio, dtype=np.float32)
    return _detectar(audio, vad) or _detectar(nivel_para_o_vad(audio), vad)


def recortar(audio, inicio_fala):
    """Trecho de N_RECORTE amostras que começa N_PRE amostras antes de `inicio_fala`."""
    inicio = inicio_fala - N_PRE
    trecho = np.zeros(N_RECORTE, dtype=np.float32)
    origem = audio[max(inicio, 0): inicio + N_RECORTE]
    destino = max(-inicio, 0)
    trecho[destino: destino + len(origem)] = origem
    return trecho


def inicio_por_energia(audio):
    """Plano B, quando o VAD não acha fala (ruído, por exemplo): usa o trecho mais forte."""
    janela = int(0.025 * FS)
    if len(audio) < janela:
        return 0
    energia = np.convolve(audio.astype(np.float64) ** 2, np.ones(janela), mode="valid")
    return max(int(np.argmax(energia)) - N_RECORTE // 3, 0)


def recortar_pelos_trechos(audio, trechos):
    """Recorte a partir de trechos de fala já detectados. Devolve (trecho de 1,1 s, achou_fala)."""
    if trechos:
        return recortar(audio, trechos[0][0]), True
    return recortar(audio, inicio_por_energia(audio) + N_PRE), False


def recortar_fala(audio, vad):
    """Devolve (trecho de 1,1 s, achou_fala) de uma gravação inteira (arquivo .wav).

    O trecho começa 0,3 s antes do primeiro trecho de fala que o VAD encontrar. No
    microfone, o jarbas.py não usa esta função: ele chama `recortar` com o início que o
    VAD em tempo real marcou, que é o mesmo que o VAD acha olhando a gravação inteira.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    return recortar_pelos_trechos(audio, trechos_de_fala(audio, vad))


def partes_sem_fala(audio, trechos, margem=0.1):
    """Junta os pedaços do áudio fora da fala (com margem de 0,1 s); servem de ruído de fundo."""
    m = int(margem * FS)
    livre = np.ones(len(audio), dtype=bool)
    for ini, fim in trechos:
        livre[max(ini - m, 0): fim + m] = False
    return audio[livre]
