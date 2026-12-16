"""Grava o ruído de fundo da casa (TV, ventilador, rua…) para o aumento de dados do treino.

Cada gravação vai para ruidos/<nome>_<data-hora>_<n>.wav, em mono, 16 kHz e 16 bits. Quando o
mfcc.py roda, ele mistura pedaços desses arquivos às cópias do treino, para a rede aprender
a reconhecer os comandos com o barulho do lugar onde o JARBAS vai ser usado.

Grave com o mesmo microfone que o jarbas.py vai usar, e sem ninguém dizer os comandos: a
cópia de "café" com uma voz dizendo "sala" ao fundo ensinaria errado.

Uso:
  python gravar_ruido.py --nome ventilador
  python gravar_ruido.py --nome tv --segundos 60 --repeticoes 3
  python gravar_ruido.py --listar-dispositivos
"""
import argparse
import re
from datetime import datetime

import numpy as np

import config as C
import segmentador as S
from audio_io import gravar, listar_dispositivos, salvar_wav, taxa_do_microfone


def conferir(audio, vad):
    """Avisos simples sobre a gravação: sem som, saturada ou com fala."""
    if np.sqrt(np.mean(audio ** 2)) < 1e-4:
        return "quase sem som (confira o microfone e o volume de entrada)"
    if np.max(np.abs(audio)) > 0.99:
        return "saturada (afaste o microfone da fonte do ruído ou abaixe o volume de entrada)"
    # sem o ajuste de volume de trechos_de_fala, que pode tomar ruído baixo por fala
    fala = sum(fim - ini for ini, fim in S._detectar(audio, vad)) / C.FS
    if fala:
        return f"com cerca de {fala:.1f} s de fala (se for TV ou rádio, pode guardar; se alguém disse um comando, repita)"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nome", help="que ruído é, sem espaços (ex.: ventilador, tv, rua)")
    parser.add_argument("--segundos", type=float, default=30.0, help="duração de cada gravação, de 2 a 600 (padrão: 30)")
    parser.add_argument("--repeticoes", type=int, default=1, help="quantas gravações fazer (padrão: 1)")
    parser.add_argument("--dispositivo", type=int, help="número do microfone (veja --listar-dispositivos)")
    parser.add_argument("--listar-dispositivos", action="store_true")
    args = parser.parse_args()
    if args.listar_dispositivos:
        listar_dispositivos()
        return
    if not args.nome or not re.fullmatch(r"[\w-]+", args.nome):
        raise SystemExit("Informe --nome só com letras, números, '-' ou '_' (ex.: --nome ventilador).")
    if not 2 <= args.segundos <= 600:
        raise SystemExit("--segundos precisa estar entre 2 e 600.")
    taxa_do_microfone(args.dispositivo)        # confere o microfone antes de começar

    vad = S.carregar_vad()
    n = 1
    while n <= args.repeticoes:
        comando = input(f"\n[{args.nome} {n}/{args.repeticoes}] Ligue a fonte do ruído e não diga os comandos. "
                        f"Enter grava {args.segundos:g} s, 'q' sai: ").strip().lower()
        if comando == "q":
            return
        print("Gravando… (Ctrl+C cancela)")
        audio = gravar(args.segundos, args.dispositivo)
        aviso = conferir(audio, vad)
        if aviso and input(f"Atenção: gravação {aviso}. Enter repete, 'g' guarda assim: ").strip().lower() != "g":
            continue
        caminho = C.PASTA_RUIDOS / f"{args.nome}_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{n}.wav"
        salvar_wav(caminho, audio)
        print(f"guardado: {C.PASTA_RUIDOS.name}/{caminho.name}")
        n += 1
    print("\nPronto. Rode python mfcc.py e python treino.py para usar os ruídos novos.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelado: a gravação em andamento não foi guardada.")
