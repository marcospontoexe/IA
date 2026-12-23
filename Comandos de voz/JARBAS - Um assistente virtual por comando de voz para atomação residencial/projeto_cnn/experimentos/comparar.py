"""Compara redes, entradas e ajustes de treino, para escolher a configuração do treino.py.

Cada configuração é treinada em mais de uma divisão dos locutores entre treino, validação e teste.
A divisão 2018 é a do projeto; as outras são sorteios novos. Assim dá para ver se uma
configuração é melhor de verdade ou se só teve sorte com quem caiu na validação.

O treino segue o treino.py (AdamW, lote de 64, early stopping na validação com paciência 10 e até 40
épocas), e a configuração "1d-dropout-0.5" é a que virou o modelo do projeto. A "mlp" é a rede do
projeto anterior, com os hiperparâmetros dela.

Cada treino usa um núcleo do processador e acrescenta uma linha em experimentos/resultados.csv. O que já
está no arquivo não é treinado de novo.

Uso (nesta pasta):
  python comparar.py --listar                            # mostra as configurações
  python comparar.py                                     # todas, nas divisões 2018, 1 e 2
  python comparar.py --so mlp 1d-dropout-0.5 --divisoes 3 4
  python comparar.py --so mlp --divisoes 2018 --sementes 1 2
"""
import os
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dct
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
import features as F
import treino as T

RESULTADOS = Path(__file__).resolve().parent / "resultados.csv"
TEMPORARIOS = Path(tempfile.gettempdir()) / "jarbas-cnn-experimentos"   # cerca de 150 MB por divisão
CONJUNTOS = ("treino", "validacao", "teste", "teste_ruido")

PADRAO = {"rede": "1d", "entrada": "logmel40", "canais": (64, 96, 128), "nucleo": 9, "resumo": "media",
          "dropout": 0.3, "taxa": 1e-3, "mascaras": True}
DOIS_D = {"rede": "2d", "canais": (16, 32, 64), "nucleo": 3}
CONFIGURACOES = {
    # projeto anterior
    "mlp": {"rede": "mlp", "entrada": "mfcc13", "canais": (256,), "nucleo": 0, "resumo": "achatar", "mascaras": False},
    # 1ª rodada: convolução 2D com média global, mudando uma coisa por vez
    "2d-media": {**DOIS_D},
    "2d-media-mfcc": {**DOIS_D, "entrada": "mfcc13"},
    "2d-media-26-faixas": {**DOIS_D, "entrada": "logmel26"},
    "2d-media-sem-cmn": {**DOIS_D, "entrada": "logmel40sem"},
    "2d-media-sem-mascaras": {**DOIS_D, "mascaras": False},
    "2d-media-taxa-0.003": {**DOIS_D, "taxa": 3e-3},
    "2d-media-dropout-0.5": {**DOIS_D, "dropout": 0.5},
    "2d-media-4-blocos": {**DOIS_D, "canais": (16, 32, 64, 128)},
    "2d-media-larga": {**DOIS_D, "canais": (24, 48, 96)},
    "2d-media-so-no-tempo": {**DOIS_D, "resumo": "tempo"},
    "2d-achatada": {**DOIS_D, "resumo": "achatar"},
    "ds-cnn": {"rede": "ds", "canais": (64, 64, 64, 64, 64), "nucleo": 3},
    "1d": {},
    # 2ª rodada: em volta das duas melhores da primeira
    "2d-achatada-mfcc": {**DOIS_D, "resumo": "achatar", "entrada": "mfcc13"},
    "2d-achatada-26-faixas": {**DOIS_D, "resumo": "achatar", "entrada": "logmel26"},
    "2d-achatada-dropout-0.5": {**DOIS_D, "resumo": "achatar", "dropout": 0.5},
    "1d-achatada": {"resumo": "achatar"},
    "1d-sem-mascaras": {"mascaras": False},
    "1d-mfcc": {"entrada": "mfcc13"},
    "1d-26-faixas": {"entrada": "logmel26"},
    "1d-filtro-5": {"nucleo": 5},
    "1d-menor": {"canais": (32, 48, 64)},
    "1d-maior": {"canais": (96, 144, 192)},
    "1d-dropout-0.5": {"dropout": 0.5},                                   # a escolhida
    "1d-dropout-0.5-26-faixas": {"dropout": 0.5, "entrada": "logmel26"},
}
CONFIGURACOES = {nome: {**PADRAO, **c} for nome, c in CONFIGURACOES.items()}
COLUNAS = ["configuracao", *PADRAO, "pesos", "divisao", "semente", "erro_validacao", "acerto_validacao", "acerto_teste",
           "acerto_comandos", "acerto_ruido", "desconhecido_certos", "jarbas_certos", "melhor_epoca", "epocas", "segundos"]


# --- entradas -----------------------------------------------------------------------------------
def entradas(recortes):
    """As quatro entradas comparadas, a partir dos mesmos recortes de áudio."""
    def log_mel(potencia, n):
        return np.log(np.maximum(potencia @ filtros[n].T, np.finfo(float).eps))

    def sem_media(x):
        return x - x.mean(axis=0)

    filtros = {n: F.banco_de_filtros_mel(n) for n in (26, 40)}
    saidas = {"logmel40": [], "logmel40sem": [], "logmel26": [], "mfcc13": []}
    for audio in recortes:
        potencia = F.etapas(audio)["potencia"]
        lm40, lm26 = log_mel(potencia, 40), log_mel(potencia, 26)
        mfcc = dct(lm26, type=2, axis=1, norm="ortho")[:, :13]             # como no features.py da MLP
        mfcc[:, 0] = np.log(np.maximum(potencia.sum(axis=1), np.finfo(float).eps))
        saidas["logmel40"].append(sem_media(lm40.astype(np.float32)))
        saidas["logmel40sem"].append(lm40.astype(np.float32))
        saidas["logmel26"].append(sem_media(lm26.astype(np.float32)))
        saidas["mfcc13"].append(sem_media(mfcc).astype(np.float32))
    return {nome: np.stack(x) for nome, x in saidas.items()}


def preparar(divisao):
    """Separa os locutores com a semente `divisao` e guarda as entradas na pasta temporária."""
    pasta = TEMPORARIOS / f"divisao_{divisao}"
    if (pasta / "pronto").exists():
        return
    import preparar_dados
    pasta.mkdir(parents=True, exist_ok=True)
    conjuntos, _ = preparar_dados.montar(divisao)
    for nome, exemplos in conjuntos.items():
        np.save(pasta / f"y_{nome}.npy", np.array([e["rotulo"] for e in exemplos], dtype=np.int64))
        for entrada, X in entradas([e["recorte"] for e in exemplos]).items():
            np.save(pasta / f"{entrada}_{nome}.npy", X)
    (pasta / "pronto").touch()


def ler(divisao, entrada):
    pasta = TEMPORARIOS / f"divisao_{divisao}"
    return {n: (torch.from_numpy(np.load(pasta / f"{entrada}_{n}.npy")), torch.from_numpy(np.load(pasta / f"y_{n}.npy")))
            for n in CONJUNTOS}


# --- redes ----------------------------------------------------------------------------------------
class Rede(nn.Module):
    """As redes comparadas. x: (exemplos, quadros, coeficientes ou faixas)."""

    def __init__(self, n_faixas, c):
        super().__init__()
        self.tipo, self.resumo = c["rede"], c["resumo"]
        formato = (F.N_QUADROS * n_faixas,) if self.tipo == "mlp" else (n_faixas,)
        self.register_buffer("media", torch.zeros(formato))
        self.register_buffer("desvio", torch.ones(formato))
        canais, k, camadas = c["canais"], c["nucleo"], []

        def conv2d(e, s, k, passo=1, grupos=1):
            return [nn.Conv2d(e, s, k, stride=passo, padding=k // 2, groups=grupos, bias=False), nn.BatchNorm2d(s), nn.ReLU()]

        if self.tipo == "mlp":                    # o MFCC achatado -> camada oculta
            camadas = [nn.Linear(formato[0], canais[0]), nn.ReLU()]
        elif self.tipo == "1d":                   # a do modelo.py: anda só no tempo
            for e, s in zip((n_faixas,) + canais[:-1], canais):
                camadas += [nn.Conv1d(e, s, k, padding=k // 2, bias=False), nn.BatchNorm1d(s), nn.ReLU(), nn.MaxPool1d(2)]
        elif self.tipo == "2d":                   # anda no tempo e na frequência, como numa foto
            for e, s in zip((1,) + canais[:-1], canais):
                camadas += conv2d(e, s, k) + [nn.MaxPool2d(2)]
        elif self.tipo == "ds":                   # DS-CNN do artigo "Hello Edge": convoluções separáveis
            camadas = conv2d(1, canais[0], 5, passo=2)
            for e, s in zip(canais[:-1], canais[1:]):
                camadas += conv2d(e, e, k, grupos=e) + conv2d(e, s, 1)
        self.camadas = nn.Sequential(*camadas)
        with torch.no_grad():
            self.camadas.eval()
            n = self.resumir(self.camadas(self.formar(torch.zeros(1, F.N_QUADROS, n_faixas)))).shape[1]
            self.camadas.train()
        self.dropout, self.saida = nn.Dropout(c["dropout"]), nn.Linear(n, len(C.CLASSES))

    def formar(self, x):
        z = ((x.flatten(1) if self.tipo == "mlp" else x) - self.media) / self.desvio
        return {"mlp": z, "1d": z.transpose(1, -1), "2d": z[:, None], "ds": z[:, None]}[self.tipo]

    def resumir(self, h):
        """O que sobra das convoluções para a última camada."""
        if self.resumo == "achatar":              # todos os valores, em fila
            return h.flatten(1)
        if self.resumo == "tempo":                # média só no tempo: guarda a posição na frequência
            return h.mean(2).flatten(1)
        return h.flatten(2).mean(2)               # média de tudo: um número por canal

    def forward(self, x):
        return self.saida(self.dropout(self.resumir(self.camadas(self.formar(x)))))


# --- treino e medida ----------------------------------------------------------------------------------
def treinar(dados, c, semente):
    torch.manual_seed(semente)
    (Xtr, ytr), (Xva, yva) = dados["treino"], dados["validacao"]
    rede = Rede(Xtr.shape[2], c)
    if c["rede"] == "mlp":                        # hiperparâmetros do projeto da MLP
        X = Xtr.flatten(1)
        rede.media.copy_(X.mean(0)); rede.desvio.copy_(X.std(0).clamp_min(1e-6))
        otimizador, paciencia, max_epocas = torch.optim.Adam(rede.parameters(), lr=c["taxa"], weight_decay=1e-3), 20, 300
    else:
        rede.media.copy_(Xtr.mean((0, 1))); rede.desvio.copy_(Xtr.std((0, 1)).clamp_min(1e-6))
        if c["rede"] != "1d":
            rede = rede.to(memory_format=torch.channels_last)              # só muda a velocidade
        otimizador, paciencia, max_epocas = torch.optim.AdamW(rede.parameters(), lr=c["taxa"], weight_decay=1e-2), 10, 40
    perda, melhor = nn.CrossEntropyLoss(), (float("inf"), 0, None)
    for epoca in range(1, max_epocas + 1):
        rede.train()
        for lote in torch.randperm(len(ytr)).split(64):
            x = Xtr[lote]
            if c["mascaras"]:
                x = T.mascarar(x, rede.media, max_faixas=max(1, round(0.15 * x.shape[2])))
            otimizador.zero_grad()
            perda(rede(x), ytr[lote]).backward()
            otimizador.step()
        erro = perda(T.logits(rede, Xva, len(Xva)), yva).item()
        if erro < melhor[0] - 1e-4:
            melhor = (erro, epoca, {k: v.clone() for k, v in rede.state_dict().items()})
        elif epoca - melhor[1] >= paciencia:
            break
    rede.load_state_dict(melhor[2])
    return rede, melhor[0], melhor[1], epoca


def rodar(nome, divisao, semente):
    torch.set_num_threads(1)                      # um núcleo por treino, e o resultado se repete
    c, inicio = CONFIGURACOES[nome], time.time()
    dados = ler(divisao, c["entrada"])
    rede, erro, melhor_epoca, epocas = treinar(dados, c, semente)
    certo = {n: T.prever(rede, X) == y for n, (X, y) in dados.items() if n != "treino"}
    y, ok = dados["teste"][1], certo["teste"]
    comandos, jarbas = y != C.CLASSE_DESCONHECIDO, y == C.CLASSES.index("jarbas")

    def acerto(x):
        return round(x.float().mean().item(), 4)

    return {"configuracao": nome, **c, "canais": "-".join(map(str, c["canais"])), "pesos": sum(p.numel() for p in rede.parameters()),
            "divisao": divisao, "semente": semente, "erro_validacao": round(erro, 4), "acerto_validacao": acerto(certo["validacao"]),
            "acerto_teste": acerto(ok), "acerto_comandos": acerto(ok[comandos]), "acerto_ruido": acerto(certo["teste_ruido"]),
            "desconhecido_certos": int(ok[~comandos].sum()), "jarbas_certos": int(ok[jarbas].sum()),
            "melhor_epoca": melhor_epoca, "epocas": epocas, "segundos": round(time.time() - inicio)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--so", nargs="+", choices=CONFIGURACOES, metavar="NOME", help="só estas configurações")
    parser.add_argument("--divisoes", type=int, nargs="+", default=[2018, 1, 2])
    parser.add_argument("--sementes", type=int, nargs="+", default=[C.SEMENTE], help="sorteio dos pesos iniciais")
    parser.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="treinos ao mesmo tempo")
    parser.add_argument("--listar", action="store_true", help="mostra as configurações e sai")
    args = parser.parse_args()
    if args.listar:
        for nome, c in CONFIGURACOES.items():
            print(f"{nome:26s}", c)
        return

    feitos = set()
    if RESULTADOS.exists():
        with open(RESULTADOS, encoding="utf-8", newline="") as f:
            feitos = {(l["configuracao"], int(l["divisao"]), int(l["semente"])) for l in csv.DictReader(f)}
    fila = [(n, d, s) for d in args.divisoes for s in args.sementes for n in (args.so or CONFIGURACOES) if (n, d, s) not in feitos]
    print(f"{len(fila)} treinos a fazer, {args.processos} por vez")
    for divisao in sorted({d for _, d, _ in fila}):
        preparar(divisao)
    with ProcessPoolExecutor(args.processos) as executor:
        for tarefa in as_completed([executor.submit(rodar, *item) for item in fila]):
            linha = tarefa.result()
            novo = not RESULTADOS.exists()
            with open(RESULTADOS, "a", encoding="utf-8", newline="") as f:
                escritor = csv.DictWriter(f, COLUNAS)
                if novo:
                    escritor.writeheader()
                escritor.writerow(linha)
            print(f"{linha['configuracao']:26s} divisão {linha['divisao']}: erro na validação {linha['erro_validacao']:.3f}, "
                  f"acerto {linha['acerto_validacao']:.1%} | {linha['pesos']} pesos, {linha['segundos']} s", flush=True)


if __name__ == "__main__":
    main()
