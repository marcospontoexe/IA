"""Treina a CNN (PyTorch) com os dados do preparar_dados.py e grava os pesos em modelo/jarbas_cnn.pt.

Tudo que é ajuste usa o conjunto de VALIDAÇÃO; o TESTE só é usado no fim, uma vez:
- early stopping: a cada época o erro na validação é medido; se não melhorar por
  `--paciencia` épocas, o treino para e fica com os pesos da melhor época;
- limiar de confiança: escolhido na validação. Na execução, se a rede tiver menos
  confiança que isso, a resposta vira "desconhecido".
Os valores padrão são os da configuração escolhida em experimentos/comparar.py.
Também grava modelo/relatorio.json, modelo/curvas.png e modelo/matriz_confusao.png.

Uso:  python treino.py                       (cerca de 2 minutos, sem placa de vídeo)
      python treino.py --canais 32 48 64     (experimenta uma rede menor)
"""
import os
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "-1")   # antes do torch: no Windows, acelera o treino

import argparse
import json

import numpy as np
import torch
from torch import nn

import config as C
import features as F
import modelo as M

MAX_QUADROS, MAX_FAIXAS = 14, 6   # tamanho máximo das máscaras: 140 ms e 6 das 40 faixas


def ler(nome):
    caminho = C.PASTA_DADOS / f"{nome}.npz"
    if not caminho.exists():
        raise SystemExit(f"Não achei {caminho}. Rode antes: python preparar_dados.py")
    with np.load(caminho) as z:
        return torch.from_numpy(z["X"]), torch.from_numpy(z["y"])


def logits(modelo, X, lote=512):
    modelo.eval()
    with torch.no_grad():
        return torch.cat([modelo(x) for x in X.split(lote)])


def prever(modelo, X, limiar=0.0):
    """Classe de maior probabilidade; abaixo do limiar de confiança, vira "desconhecido"."""
    p = torch.softmax(logits(modelo, X), dim=1)
    pred = p.argmax(1)
    pred[p.max(1).values < limiar] = C.CLASSE_DESCONHECIDO
    return pred


def mascarar(x, media, max_quadros=MAX_QUADROS, max_faixas=MAX_FAIXAS):
    """Apaga um pedaço do tempo e um da frequência de cada exemplo, sorteados a cada lote.

    Com isso, a rede não pode depender de um único som da palavra nem de uma única faixa. O
    pedaço apagado recebe a média da faixa, que vira zero na padronização da entrada.
    """
    n, quadros, faixas = x.shape
    largura = torch.randint(0, max_quadros + 1, (n, 1))
    inicio = (torch.rand(n, 1) * (quadros - largura)).long()
    q = torch.arange(quadros)
    no_tempo = (q >= inicio) & (q < inicio + largura)
    largura = torch.randint(0, max_faixas + 1, (n, 1))
    inicio = (torch.rand(n, 1) * (faixas - largura)).long()
    f = torch.arange(faixas)
    na_frequencia = (f >= inicio) & (f < inicio + largura)
    return torch.where(no_tempo[:, :, None] | na_frequencia[:, None, :], media, x)


def treinar(Xtr, ytr, Xva, yva, hp, semente, mostrar=True):
    """Treina com early stopping na validação. Devolve (modelo na melhor época, histórico)."""
    torch.manual_seed(semente)
    modelo = M.CNNJarbas(Xtr.shape[2], len(C.CLASSES), hp["canais"], hp["nucleo"], hp["dropout"])
    modelo.media.copy_(Xtr.mean((0, 1)))
    modelo.desvio.copy_(Xtr.std((0, 1)).clamp_min(1e-6))
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=hp["taxa"], weight_decay=hp["decaimento"])
    perda = nn.CrossEntropyLoss()
    chaves = ("perda_treino", "perda_validacao", "acerto_treino", "acerto_validacao")
    hist = {k: [] for k in chaves}
    hist["melhor_perda_validacao"], melhor_estado, sem_melhorar = float("inf"), None, 0
    for epoca in range(1, hp["max_epocas"] + 1):
        modelo.train()
        for lote in torch.randperm(len(ytr)).split(hp["lote"]):
            x = mascarar(Xtr[lote], modelo.media) if hp["mascaras"] else Xtr[lote]
            otimizador.zero_grad()
            perda(modelo(x), ytr[lote]).backward()
            otimizador.step()
        s_tr, s_va = logits(modelo, Xtr), logits(modelo, Xva)
        valores = (perda(s_tr, ytr).item(), perda(s_va, yva).item(),
                   (s_tr.argmax(1) == ytr).float().mean().item(), (s_va.argmax(1) == yva).float().mean().item())
        for k, v in zip(chaves, valores):
            hist[k].append(v)
        if valores[1] < hist["melhor_perda_validacao"] - 1e-4:
            hist["melhor_perda_validacao"], hist["melhor_epoca"], sem_melhorar = valores[1], epoca, 0
            melhor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhorar += 1
        if mostrar:
            print(f"época {epoca:3d} | perda treino {valores[0]:.3f} validação {valores[1]:.3f} "
                  f"| acerto treino {valores[2]:.1%} validação {valores[3]:.1%}", flush=True)
        if sem_melhorar >= hp["paciencia"]:
            if mostrar:
                print(f"parada antecipada na época {epoca}: a validação não melhora há {hp['paciencia']} épocas")
            break
    modelo.load_state_dict(melhor_estado)
    modelo.eval()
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
    parser.add_argument("--canais", type=int, nargs="+", default=[64, 96, 128],
                        help="canais de cada bloco de convolução; a quantidade de números é a de blocos")
    parser.add_argument("--nucleo", type=int, default=9, help="largura do filtro no tempo, em quadros (número ímpar)")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--sem-mascaras", dest="mascaras", action="store_false", help="treina sem apagar pedaços da entrada")
    parser.add_argument("--taxa", type=float, default=1e-3, help="taxa de aprendizado do AdamW")
    parser.add_argument("--decaimento", type=float, default=1e-2, help="weight decay")
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--max-epocas", type=int, default=40)
    parser.add_argument("--paciencia", type=int, default=10, help="épocas sem melhorar antes de parar")
    parser.add_argument("--semente", type=int, default=C.SEMENTE)
    args = parser.parse_args()
    if args.nucleo % 2 == 0:
        raise SystemExit("--nucleo precisa ser ímpar, para o filtro ter um quadro no centro.")
    hp = {k: getattr(args, k) for k in ("canais", "nucleo", "dropout", "mascaras", "taxa", "decaimento",
                                        "lote", "max_epocas", "paciencia")}
    # Com outro número de núcleos, as somas são feitas em outra ordem, o arredondamento muda e o treino sai
    # um pouco diferente. Fixo em 2, ele se repete.
    torch.set_num_threads(2)

    (Xtr, ytr), (Xva, yva), (Xte, yte), (Xr, yr) = map(ler, ("treino", "validacao", "teste", "teste_ruido"))
    if Xtr.shape[1:] != (F.N_QUADROS, F.N_FAIXAS):
        raise SystemExit("Os dados não batem com features.py. Rode python preparar_dados.py de novo.")
    print(f"treino {len(ytr)} | validação {len(yva)} | teste {len(yte)} | entrada {Xtr.shape[1]} quadros x {Xtr.shape[2]} faixas")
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
        "acerto_teste_com_ruido_10dB": (prever(modelo, Xr, limiar) == yr).float().mean().item(),
    }
    n_pesos = sum(p.numel() for p in modelo.parameters())
    hiper = {"n_faixas": Xtr.shape[2], **hp, "semente": args.semente, "n_pesos": n_pesos}
    M.salvar(modelo, C.ARQUIVO_MODELO, C.CLASSES, F.CONFIG, hiper, metricas)
    (C.PASTA_MODELO / "relatorio.json").write_text(json.dumps(
        {"hiperparametros": hiper, "metricas": metricas, "historico": hist}, ensure_ascii=False, indent=2), encoding="utf-8")
    graficos(hist, matriz)

    print(f"\nmelhor época: {hist['melhor_epoca']} | limiar de confiança: {limiar:.2f} "
          f"| acerto na validação: {acerto_va:.1%} | {n_pesos} pesos")
    print(f"ACERTO NO TESTE (locutores nunca vistos): {metricas['acerto_teste']:.1%} "
          f"(sem limiar: {metricas['acerto_teste_sem_limiar']:.1%}) "
          f"| só os 10 comandos: {metricas['acerto_teste_so_comandos']:.1%} "
          f"| com ruído de 10 dB: {metricas['acerto_teste_com_ruido_10dB']:.1%}")
    for c, v in metricas["acerto_por_classe_teste"].items():
        print(f"    {c:16s} {v:6.1%}")
    print(f"modelo gravado em {C.ARQUIVO_MODELO}")


if __name__ == "__main__":
    main()
