"""Mede quanto cada rede aguenta a palavra fora do lugar.

Treina algumas configurações do comparar.py na divisão do projeto e mede o acerto nos comandos da
VALIDAÇÃO com a palavra adiantada ou atrasada em até 200 ms. A pergunta é se vale a pena guardar a posição de
cada resposta (redes "achatadas") ou tirar a média no tempo. Grava experimentos/deslocamento.csv.

Uso (na pasta do projeto):  python experimentos/deslocamento.py     (cerca de 5 minutos)
"""
import comparar as K                              # primeiro: ajusta o PyTorch e o caminho dos módulos

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

import aumento as A
import config as C
import preparar_dados
import treino as T

REDES = ["1d-dropout-0.5", "1d-achatada", "2d-achatada", "mlp"]
DESLOCAMENTOS = range(-200, 201, 50)              # em ms; negativo = a palavra começa mais cedo


def medir(nome, movidas, y):
    """Acerto da configuração em cada deslocamento."""
    torch.set_num_threads(1)
    c = K.CONFIGURACOES[nome]
    rede, *_ = K.treinar(K.ler(C.SEMENTE, c["entrada"]), c, C.SEMENTE)
    return [round((T.prever(rede, torch.from_numpy(X)) == y).float().mean().item(), 4) for X in movidas]


def main():
    K.preparar(C.SEMENTE)
    conjuntos, _ = preparar_dados.montar(C.SEMENTE)
    comandos = [e for e in conjuntos["validacao"] if e["rotulo"] != C.CLASSE_DESCONHECIDO]
    y = torch.tensor([e["rotulo"] for e in comandos])
    movidas = [K.entradas([A.deslocar(e["recorte"], d * C.FS // 1000) for e in comandos]) for d in DESLOCAMENTOS]
    with ProcessPoolExecutor(min(len(REDES), 4)) as executor:
        tarefas = {n: executor.submit(medir, n, [m[K.CONFIGURACOES[n]["entrada"]] for m in movidas], y) for n in REDES}
        acertos = {n: t.result() for n, t in tarefas.items()}
    destino = Path(__file__).resolve().parent / "deslocamento.csv"
    with open(destino, "w", encoding="utf-8", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow(["configuracao", "deslocamento_ms", "acerto"])
        for nome in REDES:
            escritor.writerows([nome, d, a] for d, a in zip(DESLOCAMENTOS, acertos[nome]))
            print(f"{nome:16s}", " ".join(f"{d}: {a:.1%}" for d, a in zip(DESLOCAMENTOS, acertos[nome])))
    print(f"{len(comandos)} gravações de comandos da validação | gravado em {destino}")


if __name__ == "__main__":
    main()
