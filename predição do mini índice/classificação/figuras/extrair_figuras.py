# -*- coding: utf-8 -*-
"""Extrai do notebook as figuras usadas no README.

Uso, a partir da pasta do projeto, depois de executar o notebook inteiro:
    python figuras/extrair_figuras.py

As figuras não são desenhadas aqui: o script só copia, como PNG, a saída
gravada das células do notebook. Assim cada figura do README tem a mesma
origem que o número que ela ilustra. Cada célula é localizada por um trecho
do próprio código, e não pela posição, para o script continuar funcionando
se o notebook ganhar ou perder células.
"""
import base64
import json
import os
import sys

NOTEBOOK = "classificação Compra-Lateral-Venda do WIN M5.ipynb"
PASTA = "figuras"

# arquivo de saída -> trecho que identifica a célula de código que gera a figura
FIGURAS = {
    "modelos-tabulares.png": 'ordem = tabela.sort_values("acc_media")',
    "permutacao.png": "# escolhe o melhor de cada categoria",
    "backtest-walk-forward.png": "def backtest(",
    "holdout.png": "EXECUTAR_HOLDOUT =",
    "holdout-contra-acaso.png": "# A.26:",
}


def main():
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))
    os.makedirs(PASTA, exist_ok=True)
    faltando = []
    for arquivo, marcador in FIGURAS.items():
        celulas = [c for c in nb["cells"]
                   if c["cell_type"] == "code" and marcador in "".join(c["source"])]
        if len(celulas) != 1:
            faltando.append(f"{arquivo}: {len(celulas)} células com o marcador {marcador!r}")
            continue
        pngs = [o["data"]["image/png"] for o in celulas[0].get("outputs", [])
                if "image/png" in o.get("data", {})]
        if not pngs:
            faltando.append(f"{arquivo}: a célula não tem figura gravada (execute o notebook)")
            continue
        destino = os.path.join(PASTA, arquivo)
        with open(destino, "wb") as fh:
            fh.write(base64.b64decode(pngs[-1]))
        print(f"gravado {destino}  (execution_count {celulas[0].get('execution_count')})")
    for f in faltando:
        print("FALHOU", f)
    return 1 if faltando else 0


if __name__ == "__main__":
    sys.exit(main())
