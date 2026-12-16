"""Monta os conjuntos de treino, validação e teste a partir dos áudios e grava os CSVs de atributos.

A ordem das etapas importa:
1. lista os .wav de cada classe e descarta arquivos com defeito;
2. separa treino, validação e teste POR LOCUTOR, para que a mesma pessoa nunca
   apareça em dois conjuntos;
3. recorta a fala de cada áudio (segmentador.py, com o VAD);
4. cria exemplos da classe "desconhecido" dentro de cada conjunto, a partir dos
   áudios daquele conjunto (palavras invertidas, palavras emendadas e só ruído);
5. aumenta os dados SÓ do treino (aumento.py), equilibrando as classes; se houver .wav
   em ruidos/ (gravar_ruido.py), metade dos ruídos sorteados vem de lá;
6. calcula os atributos (features.py) e grava em dados/:
   treino.csv, validacao.csv, teste.csv e teste_ruido.csv (o teste com ruído de fundo).

Uso:  python mfcc.py            (opções: --fator 3 --semente 2018)
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import aumento as A
import config as C
import features as F
import segmentador as S
from audio_io import ler_wav

CONJUNTOS = ("treino", "validacao", "teste")


def grupo_do_arquivo(classe, caminho):
    """Identifica o locutor. Banco do TCC: 1.wav, 2.wav… (cada voluntário gravou 3 vezes seguidas).
    Gravações novas: <locutor>_<data>_<n>.wav (banco_dados.py)."""
    nome = caminho.stem
    if nome.isdigit():
        return f"tcc/{classe}/{(int(nome) - 1) // C.ARQUIVOS_POR_LOCUTOR_TCC}"
    return "locutor/" + nome.split("_")[0]


def listar_gravacoes():
    gravacoes, descartados = [], []
    for indice, pasta in enumerate(C.PASTAS_CLASSES):
        for caminho in sorted((C.PASTA_DATASET / pasta).glob("*.wav")):
            audio, problema = ler_wav(caminho)
            if audio is None or len(audio) < F.N_AMOSTRAS:
                descartados.append(f"{pasta}/{caminho.name}: {problema or 'curto demais'}")
                continue
            gravacoes.append({"audio": audio, "rotulo": indice, "origem": f"{pasta}/{caminho.name}",
                              "grupo": grupo_do_arquivo(C.CLASSES[indice], caminho)})
    return gravacoes, descartados


def sortear_conjuntos(grupos, rng):
    """Distribui grupos (locutores) entre treino, validação e teste nas proporções do config."""
    grupos = sorted(grupos)
    rng.shuffle(grupos)
    n = len(grupos)
    n_val = round(n * C.PROPORCAO_VALIDACAO)
    n_teste = n - round(n * C.PROPORCAO_TREINO) - n_val
    if n >= 3:
        n_val, n_teste = max(n_val, 1), max(n_teste, 1)
    n_treino = n - n_val - n_teste
    return {g: ("treino" if i < n_treino else "validacao" if i < n_treino + n_val else "teste")
            for i, g in enumerate(grupos)}


def separar_por_locutor(gravacoes, rng):
    """Os grupos do TCC são sorteados dentro de cada classe (os números dos arquivos não
    identificam a pessoa entre classes). Os locutores novos são sorteados uma vez só, e
    cada pessoa fica no mesmo conjunto em todas as classes."""
    destino = {}
    tcc_por_classe = defaultdict(set)
    novos = set()
    for g in gravacoes:
        (tcc_por_classe[g["rotulo"]] if g["grupo"].startswith("tcc/") else novos).add(g["grupo"])
    for grupos in tcc_por_classe.values():
        destino.update(sortear_conjuntos(grupos, rng))
    destino.update(sortear_conjuntos(novos, rng))
    for g in gravacoes:
        g["conjunto"] = destino[g["grupo"]]


def desconhecidos_sinteticos(comandos, banco_ruidos, n, rng, da_casa=None):
    """n gravações de "desconhecido" feitas com os áudios de UM conjunto:
    - invertido: a palavra tocada de trás para frente (parece fala, mas não é comando);
    - emendado: o começo de uma palavra com o final de outra, de classes diferentes;
    - ruído: só ruído de fundo, sem fala."""
    com_fala = [g for g in comandos if g["trechos"]]
    novos = []
    for tipo in rng.choice(["invertido", "emendado", "ruido"], size=n, p=[0.4, 0.4, 0.2]):
        if tipo == "invertido":
            base = com_fala[rng.integers(len(com_fala))]
            audio, origem = base["audio"][::-1].copy(), "invertido:" + base["origem"]
        elif tipo == "emendado":
            a, b = (com_fala[i] for i in rng.choice(len(com_fala), 2, replace=False))
            while a["rotulo"] == b["rotulo"]:
                b = com_fala[rng.integers(len(com_fala))]
            meio_a = (a["trechos"][0][0] + a["trechos"][0][1]) // 2
            meio_b = (b["trechos"][0][0] + b["trechos"][0][1]) // 2
            audio = np.concatenate([a["audio"][:meio_a], b["audio"][meio_b:]])
            origem = f"emendado:{a['origem']}+{b['origem']}"
        else:
            ruido = A.trecho_de_ruido(int(C.DURACAO_GRAVACAO * C.FS), rng, banco_ruidos, da_casa)
            audio = ruido * (rng.uniform(0.003, 0.03) / (np.sqrt(np.mean(ruido ** 2)) + 1e-9))
            origem = "ruido"
        novos.append({"audio": audio.astype(np.float32), "rotulo": C.CLASSE_DESCONHECIDO,
                      "origem": origem, "grupo": "sintetico"})
    return novos


def ler_ruidos_externos():
    """(Opcional) ruído da casa gravado em ruidos/ pelo gravar_ruido.py: TV, ventilador, rua…"""
    ruidos = []
    for caminho in sorted(C.PASTA_RUIDOS.glob("*.wav")):
        audio, problema = ler_wav(caminho)
        if audio is None or len(audio) < C.FS // 2:
            print(f"    ruído ignorado: {caminho.name}: {problema or 'menos de 0,5 s'}")
            continue
        ruidos.append(audio)
    print(f"    ruídos da casa (pasta ruidos/): {len(ruidos)} arquivo(s), {sum(map(len, ruidos)) / C.FS:.0f} s")
    return ruidos


def tabela(linhas, nome):
    colunas = [f"mfcc_q{q:03d}_c{c:02d}" for q in range(F.N_QUADROS) for c in range(F.N_MFCC)]
    meta = pd.DataFrame({"rotulo": [l["rotulo"] for l in linhas],
                         "classe": [C.CLASSES[l["rotulo"]] for l in linhas],
                         "origem": [l["origem"] for l in linhas]})
    atributos = pd.DataFrame(np.stack([F.vetor_de_atributos(l["recorte"]) for l in linhas]), columns=colunas)
    df = pd.concat([meta, atributos], axis=1)
    C.PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PASTA_DADOS / f"{nome}.csv", index=False, float_format="%.6g")
    return Counter(df["classe"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fator", type=float, default=3.0,
                        help="cada classe do treino fica com fator x (tamanho da maior classe) exemplos")
    parser.add_argument("--semente", type=int, default=C.SEMENTE)
    args = parser.parse_args()
    rng = np.random.default_rng(args.semente)

    print("1/6 lendo os áudios de", C.PASTA_DATASET)
    gravacoes, descartados = listar_gravacoes()
    print(f"    {len(gravacoes)} gravações; {len(descartados)} descartadas")
    for d in descartados:
        print("    descartado:", d)

    print("2/6 separando treino, validação e teste por locutor")
    separar_por_locutor(gravacoes, rng)

    print("3/6 recortando a fala com o VAD")
    vad = S.carregar_vad()
    for g in gravacoes:
        g["trechos"] = S.trechos_de_fala(g["audio"], vad)
    bancos_ruido = {c: [p for g in gravacoes if g["conjunto"] == c
                        for p in [S.partes_sem_fala(g["audio"], g["trechos"])] if len(p) >= C.FS // 5]
                    for c in CONJUNTOS}
    externos = ler_ruidos_externos()
    da_casa = A.RuidosDaCasa(externos, args.semente)

    print("4/6 criando exemplos da classe 'desconhecido' em cada conjunto")
    for conj in CONJUNTOS:
        comandos = [g for g in gravacoes if g["conjunto"] == conj and g["rotulo"] != C.CLASSE_DESCONHECIDO]
        por_classe = Counter(g["rotulo"] for g in comandos)
        reais = sum(1 for g in gravacoes if g["conjunto"] == conj and g["rotulo"] == C.CLASSE_DESCONHECIDO)
        faltam = max(round(np.mean(list(por_classe.values()))) - reais, 0)
        novos = desconhecidos_sinteticos(comandos, bancos_ruido[conj], faltam, rng,
                                         da_casa if conj == "treino" else None)
        for g in novos:
            g["conjunto"] = conj
            g["trechos"] = S.trechos_de_fala(g["audio"], vad)
        gravacoes += novos
    for g in gravacoes:
        g["recorte"], _ = S.recortar_pelos_trechos(g["audio"], g["trechos"])

    print("5/6 aumentando os dados do treino (ruído, reverberação, velocidade, deslocamento, ganho)")
    treino = [g for g in gravacoes if g["conjunto"] == "treino"]
    contagem = Counter(g["rotulo"] for g in treino)
    alvo = int(args.fator * max(contagem.values()))
    aumentados = []
    for rotulo in sorted(contagem):
        base = [g for g in treino if g["rotulo"] == rotulo]
        for i in range(alvo - len(base)):
            b = base[i % len(base)]
            aumentados.append({"recorte": A.aumentar(b["recorte"], rng, bancos_ruido["treino"], da_casa),
                               "rotulo": rotulo, "origem": "aumento:" + b["origem"]})

    print("6/6 calculando os MFCC e gravando os CSVs em", C.PASTA_DADOS)
    resumo = {"semente": args.semente, "fator": args.fator, "descartados": descartados,
              "ruidos_externos": len(externos), "config_features": F.CONFIG, "conjuntos": {}}
    for conj in CONJUNTOS:
        linhas = [g for g in gravacoes if g["conjunto"] == conj] + (aumentados if conj == "treino" else [])
        resumo["conjuntos"][conj] = dict(tabela(linhas, conj))
    teste = [g for g in gravacoes if g["conjunto"] == "teste"]
    ruidosos = [{"recorte": A.somar_ruido(g["recorte"], A.trecho_de_ruido(F.N_AMOSTRAS, rng, bancos_ruido["teste"]), 10.0),
                 "rotulo": g["rotulo"], "origem": "ruido10dB:" + g["origem"]} for g in teste]
    resumo["conjuntos"]["teste_ruido"] = dict(tabela(ruidosos, "teste_ruido"))
    (C.PASTA_DADOS / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'classe':16s}" + "".join(f"{c:>12s}" for c in resumo["conjuntos"]))
    for classe in C.CLASSES:
        print(f"{classe:16s}" + "".join(f"{resumo['conjuntos'][c].get(classe, 0):12d}" for c in resumo["conjuntos"]))


if __name__ == "__main__":
    main()
