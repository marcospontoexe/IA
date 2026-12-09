"""Grava novos exemplos para o banco de dados com o microfone do computador.

Cada gravação tem 2 s, mono, 16 kHz e 16 bits: o mesmo formato dos 1232 áudios do TCC.
Os arquivos vão para dataset/<pasta da classe>/<locutor>_<data-hora>_<n>.wav, e cada
gravação é anotada em dataset/gravacoes_novas.csv.

Use um CÓDIGO no lugar do nome do voluntário (ex.: v07), para não gravar dados pessoais.
O código também serve para o mfcc.py manter cada pessoa num conjunto só (treino,
validação ou teste).

Para a classe "desconhecido", o script sorteia palavras que não são comandos. Esses
exemplos reais ensinam a rede a recusar o que não é comando, melhor do que os
exemplos sintéticos que o mfcc.py cria.

Uso:
  python banco_dados.py --locutor v07
  python banco_dados.py --locutor v07 --repeticoes 5 --classes jarbas desconhecido
  python banco_dados.py --listar-dispositivos
"""
import argparse
import csv
import random
from datetime import datetime

import numpy as np

import config as C
import segmentador as S
from audio_io import gravar, listar_dispositivos, salvar_wav, taxa_do_microfone

PALAVRAS_DESCONHECIDAS = [
    "janela", "porta", "banana", "computador", "jardim", "bom dia", "obrigado", "cadeira",
    "telefone", "amarelo", "cachorro", "abacaxi", "sabado", "parede", "garagem", "livro",
    "Jair", "barba", "sarda", "lindo", "desliza", "salada", "cozido", "quarteto",
]  # as últimas soam parecido com comandos: são as mais úteis para a rede aprender a recusar


def conferir(audio, vad):
    """Avisos simples sobre a gravação: muito baixa, saturada ou sem fala."""
    pico = float(np.max(np.abs(audio)))
    if pico < 0.02:
        return "muito baixa (fale mais alto ou mais perto do microfone)"
    if pico > 0.99:
        return "saturada (fale mais baixo ou mais longe)"
    if not S.trechos_de_fala(audio, vad):
        return "o detector de voz não achou fala"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--locutor", help="código do voluntário, sem o nome (ex.: v07)")
    parser.add_argument("--repeticoes", type=int, default=3)
    parser.add_argument("--classes", nargs="+", default=C.CLASSES, choices=C.CLASSES)
    parser.add_argument("--dispositivo", type=int, help="número do microfone (veja --listar-dispositivos)")
    parser.add_argument("--listar-dispositivos", action="store_true")
    args = parser.parse_args()
    if args.listar_dispositivos:
        listar_dispositivos()
        return
    if not args.locutor or "_" in args.locutor:
        raise SystemExit("Informe --locutor com um código sem '_' (ex.: --locutor v07).")
    taxa_do_microfone(args.dispositivo)        # confere o microfone antes de começar

    vad = S.carregar_vad()
    C.PASTA_DATASET.mkdir(parents=True, exist_ok=True)
    registro = C.PASTA_DATASET / "gravacoes_novas.csv"
    novo_registro = not registro.exists()
    print(f"Gravações de {C.DURACAO_GRAVACAO:.0f} s. Fale logo depois de 'Gravando…'.")
    with open(registro, "a", newline="", encoding="utf-8") as arquivo_registro:
        escritor = csv.writer(arquivo_registro, delimiter=";")
        if novo_registro:
            escritor.writerow(["arquivo", "classe", "locutor", "data"])
        for classe in args.classes:
            pasta = C.PASTA_DATASET / C.PASTAS_CLASSES[C.CLASSES.index(classe)]
            n = 1
            while n <= args.repeticoes:
                palavra = random.choice(PALAVRAS_DESCONHECIDAS) if classe == "desconhecido" else classe
                comando = input(f"\n[{classe} {n}/{args.repeticoes}] Diga: '{palavra.upper()}'. "
                                "Enter grava, 'p' pula a classe, 'q' sai: ").strip().lower()
                if comando == "q":
                    return
                if comando == "p":
                    break
                print("Gravando…")
                audio = gravar(C.DURACAO_GRAVACAO, args.dispositivo)
                aviso = conferir(audio, vad)
                if aviso and input(f"Atenção: gravação {aviso}. Enter repete, 'g' guarda assim: ").strip().lower() != "g":
                    continue
                data = datetime.now().strftime("%Y%m%d-%H%M%S")
                caminho = pasta / f"{args.locutor}_{data}_{n}.wav"
                salvar_wav(caminho, audio)
                escritor.writerow([f"{pasta.name}/{caminho.name}", classe, args.locutor, data])
                arquivo_registro.flush()
                print(f"guardado: {pasta.name}/{caminho.name}")
                n += 1
    print("\nPronto. Rode python mfcc.py e python treino.py para usar as gravações novas.")


if __name__ == "__main__":
    main()
