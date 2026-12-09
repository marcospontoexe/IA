"""Treina a MLP (PyTorch) com os CSVs do mfcc.py e grava os pesos e bias em modelo/jarbas_mlp.pt.

Tudo que é ajuste usa o conjunto de VALIDAÇÃO; o TESTE só é usado no fim, uma vez:
- early stopping: a cada época o erro na validação é medido; se não melhorar por
  `--paciencia` épocas, o treino para e fica com os pesos da melhor época;
- `--busca`: testa uma grade de hiperparâmetros e fica com a de menor erro na validação;
- limiar de confiança: escolhido na validação. Na execução, se a rede tiver menos
  confiança que isso, a resposta vira "desconhecido".
Também grava modelo/relatorio.json, modelo/curvas.png e modelo/matriz_confusao.png.

Uso:  python treino.py            (hiperparâmetros padrão, escolhidos com a busca)
      python treino.py --busca    (refaz a busca na grade, leva alguns minutos)
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

import config as C
import features as F
import modelo as M

GRADE = {"ocultos": [64, 128, 256], "dropout": [0.3, 0.5], "decaimento": [1e-4, 1e-3], "taxa": [1e-3, 3e-4]}


def ler(nome):
    caminho = C.PASTA_DADOS / f"{nome}.csv"
    if not caminho.exists():
        raise SystemExit(f"Não achei {caminho}. Rode antes: python mfcc.py")
    df = pd.read_csv(caminho)
    X = torch.tensor(df.filter(like="mfcc_").to_numpy(np.float32))
    return X, torch.tensor(df["rotulo"].to_numpy(np.int64))


def probabilidades(modelo, X):
    modelo.eval()
    with torch.no_grad():
        return torch.softmax(modelo(X), dim=1)


def prever(modelo, X, limiar=0.0):
    """Classe de maior probabilidade; abaixo do limiar de confiança, vira "desconhecido"."""
    p = probabilidades(modelo, X)
    pred = p.argmax(1)
    pred[p.max(1).values < limiar] = C.CLASSE_DESCONHECIDO
    return pred


def treinar(Xtr, ytr, Xva, yva, hp, semente, mostrar=True):
    """Treina com early stopping na validação. Devolve (modelo na melhor época, histórico)."""
    torch.manual_seed(semente)
    modelo = M.MLPJarbas(Xtr.shape[1], len(C.CLASSES), hp["ocultos"], hp["dropout"])
    modelo.media.copy_(Xtr.mean(0))
    modelo.desvio.copy_(Xtr.std(0).clamp_min(1e-6))
    otimizador = torch.optim.Adam(modelo.parameters(), lr=hp["taxa"], weight_decay=hp["decaimento"])
    perda = nn.CrossEntropyLoss()
    hist = {k: [] for k in ("perda_treino", "perda_validacao", "acerto_treino", "acerto_validacao")}
    hist["melhor_perda_validacao"], melhor_estado, sem_melhorar = float("inf"), None, 0
    for epoca in range(1, hp["max_epocas"] + 1):
        modelo.train()
        ordem = torch.randperm(len(ytr))
        for i in range(0, len(ordem), hp["lote"]):
            lote = ordem[i: i + hp["lote"]]
            otimizador.zero_grad()
            perda(modelo(Xtr[lote]), ytr[lote]).backward()
            otimizador.step()
        modelo.eval()
        with torch.no_grad():
            s_tr, s_va = modelo(Xtr), modelo(Xva)
        valores = (perda(s_tr, ytr).item(), perda(s_va, yva).item(),
                   (s_tr.argmax(1) == ytr).float().mean().item(), (s_va.argmax(1) == yva).float().mean().item())
        for k, v in zip(("perda_treino", "perda_validacao", "acerto_treino", "acerto_validacao"), valores):
            hist[k].append(v)
        if valores[1] < hist["melhor_perda_validacao"] - 1e-4:
            hist["melhor_perda_validacao"], hist["melhor_epoca"], sem_melhorar = valores[1], epoca, 0
            melhor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhorar += 1
        if mostrar and (epoca == 1 or epoca % 10 == 0):
            print(f"época {epoca:3d} | perda treino {valores[0]:.3f} validação {valores[1]:.3f} "
                  f"| acerto treino {valores[2]:.1%} validação {valores[3]:.1%}")
        if sem_melhorar >= hp["paciencia"]:
            if mostrar:
                print(f"parada antecipada na época {epoca}: a validação não melhora há {hp['paciencia']} épocas")
            break
    modelo.load_state_dict(melhor_estado)
    hist["acerto_validacao_melhor_epoca"] = hist["acerto_validacao"][hist["melhor_epoca"] - 1]
    return modelo, hist


def escolher_limiar(modelo, Xva, yva):
    """Limiar de confiança que dá o maior acerto na validação (empate: o menor limiar)."""
    melhor = (0.0, -1.0)
    for limiar in np.round(np.arange(0.0, 0.96, 0.05), 2):
        acerto = (prever(modelo, Xva, limiar) == yva).float().mean().item()
        if acerto > melhor[1] + 1e-9:
            melhor = (float(limiar), acerto)
    return melhor


def matriz_confusao(y, pred, n):
    m = np.zeros((n, n), dtype=int)
    for a, b in zip(y.tolist(), pred.tolist()):
        m[a, b] += 1
    return m


def graficos(hist, matriz):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, len(hist["perda_treino"]) + 1)
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    for eixo, chave, titulo in ((eixos[0], "perda", "Erro (entropia cruzada) por época"),
                                (eixos[1], "acerto", "Acerto por época")):
        eixo.plot(ep, hist[f"{chave}_treino"], label="treino")
        eixo.plot(ep, hist[f"{chave}_validacao"], label="validação")
        eixo.axvline(hist["melhor_epoca"], color="gray", ls="--", label="melhor época (pesos guardados)")
        eixo.set(xlabel="época", title=titulo)
        eixo.legend(); eixo.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(C.PASTA_MODELO / "curvas.png", dpi=110); plt.close(fig)

    fig, eixo = plt.subplots(figsize=(7.5, 6.5))
    eixo.imshow(matriz, cmap="Blues")
    for i in range(len(matriz)):
        for j in range(len(matriz)):
            eixo.text(j, i, matriz[i, j], ha="center", va="center", fontsize=8,
                      color="white" if matriz[i, j] > matriz.max() / 2 else "black")
    eixo.set_xticks(range(len(C.CLASSES)), C.CLASSES, rotation=60, ha="right")
    eixo.set_yticks(range(len(C.CLASSES)), C.CLASSES)
    eixo.set(xlabel="classe prevista", ylabel="classe verdadeira", title="Matriz de confusão no teste")
    fig.tight_layout(); fig.savefig(C.PASTA_MODELO / "matriz_confusao.png", dpi=110); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ocultos", type=int, default=128, help="neurônios na camada oculta")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--taxa", type=float, default=1e-3, help="taxa de aprendizado do Adam")
    parser.add_argument("--decaimento", type=float, default=1e-4, help="weight decay (regularização L2)")
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--max-epocas", type=int, default=300)
    parser.add_argument("--paciencia", type=int, default=20, help="épocas sem melhorar antes de parar")
    parser.add_argument("--semente", type=int, default=C.SEMENTE)
    parser.add_argument("--busca", action="store_true", help="escolhe os hiperparâmetros na grade GRADE")
    args = parser.parse_args()
    hp = {k: getattr(args, k) for k in ("ocultos", "dropout", "taxa", "decaimento", "lote", "max_epocas", "paciencia")}

    Xtr, ytr = ler("treino")
    Xva, yva = ler("validacao")
    Xte, yte = ler("teste")
    print(f"treino {len(ytr)} | validação {len(yva)} | teste {len(yte)} | {Xtr.shape[1]} atributos")
    if Xtr.shape[1] != F.N_ATRIBUTOS:
        raise SystemExit("Os CSVs não batem com features.py. Rode python mfcc.py de novo.")

    busca = []
    if args.busca:
        print(f"busca de hiperparâmetros: {np.prod([len(v) for v in GRADE.values()])} combinações")
        melhor = None
        for valores in itertools.product(*GRADE.values()):
            teste_hp = {**hp, **dict(zip(GRADE, valores))}
            modelo_i, hist_i = treinar(Xtr, ytr, Xva, yva, teste_hp, args.semente, mostrar=False)
            linha = {**dict(zip(GRADE, valores)), "perda_validacao": hist_i["melhor_perda_validacao"],
                     "acerto_validacao": hist_i["acerto_validacao_melhor_epoca"], "melhor_epoca": hist_i["melhor_epoca"]}
            busca.append(linha)
            print("   ", "  ".join(f"{k}={v}" for k, v in linha.items() if k in GRADE),
                  f"-> perda val {linha['perda_validacao']:.3f}, acerto val {linha['acerto_validacao']:.1%}")
            if melhor is None or linha["perda_validacao"] < melhor[0]:
                melhor = (linha["perda_validacao"], teste_hp, modelo_i, hist_i)
        _, hp, modelo, hist = melhor
        print("escolhido:", {k: hp[k] for k in GRADE})
    else:
        modelo, hist = treinar(Xtr, ytr, Xva, yva, hp, args.semente)

    limiar, acerto_va = escolher_limiar(modelo, Xva, yva)
    pred_sem = prever(modelo, Xte)
    pred = prever(modelo, Xte, limiar)
    comandos = yte != C.CLASSE_DESCONHECIDO
    matriz = matriz_confusao(yte, pred, len(C.CLASSES))
    metricas = {
        "melhor_epoca": hist["melhor_epoca"],
        "limiar_confianca": limiar,
        "acerto_validacao": acerto_va,
        "acerto_teste": (pred == yte).float().mean().item(),
        "acerto_teste_sem_limiar": (pred_sem == yte).float().mean().item(),
        "acerto_teste_so_comandos": (pred[comandos] == yte[comandos]).float().mean().item(),
        "acerto_por_classe_teste": {c: float(matriz[i, i] / max(matriz[i].sum(), 1)) for i, c in enumerate(C.CLASSES)},
        "matriz_confusao_teste": matriz.tolist(),
    }
    if (C.PASTA_DADOS / "teste_ruido.csv").exists():
        Xr, yr = ler("teste_ruido")
        metricas["acerto_teste_com_ruido_10dB"] = (prever(modelo, Xr, limiar) == yr).float().mean().item()

    hiper = {"n_entradas": Xtr.shape[1], "n_ocultos": hp["ocultos"], **hp, "semente": args.semente}
    M.salvar(modelo, C.ARQUIVO_MODELO, C.CLASSES, F.CONFIG, hiper, metricas)
    (C.PASTA_MODELO / "relatorio.json").write_text(json.dumps(
        {"hiperparametros": hiper, "metricas": metricas, "busca": busca, "historico": hist},
        ensure_ascii=False, indent=2), encoding="utf-8")
    graficos(hist, matriz)

    print(f"\nmelhor época: {hist['melhor_epoca']} | limiar de confiança: {limiar:.2f} "
          f"| acerto na validação: {acerto_va:.1%}")
    print(f"ACERTO NO TESTE (locutores nunca vistos): {metricas['acerto_teste']:.1%} "
          f"(sem limiar: {metricas['acerto_teste_sem_limiar']:.1%}) "
          f"| só os 10 comandos: {metricas['acerto_teste_so_comandos']:.1%}"
          + (f" | com ruído de 10 dB: {metricas['acerto_teste_com_ruido_10dB']:.1%}"
             if "acerto_teste_com_ruido_10dB" in metricas else ""))
    for c, v in metricas["acerto_por_classe_teste"].items():
        print(f"    {c:16s} {v:6.1%}")
    print(f"modelo gravado em {C.ARQUIVO_MODELO}")


if __name__ == "__main__":
    main()
