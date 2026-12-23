"""A rede convolucional (CNN) e as funções para gravar e ler o arquivo do modelo.

Fica num módulo separado porque o treino.py e o jarbas.py precisam montar
exatamente a mesma rede: o treino.py grava os pesos, e o jarbas.py monta a rede
de novo e carrega esses valores.
"""
import torch
from torch import nn


class CNNJarbas(nn.Module):
    """CNN 1D: a convolução anda só no tempo, e cada faixa Mel entra como um canal.

    Cada bloco tem convolução -> BatchNorm -> ReLU -> metade do tempo (MaxPool). Depois do
    último, sobra um número por canal: a média dele no tempo. A padronização da entrada (média
    e desvio de cada faixa no treino) fica dentro do modelo, como "buffers", para viajar
    junto com os pesos no mesmo arquivo.
    """

    def __init__(self, n_faixas, n_classes, canais=(64, 96, 128), nucleo=9, dropout=0.5):
        super().__init__()
        self.register_buffer("media", torch.zeros(n_faixas))
        self.register_buffer("desvio", torch.ones(n_faixas))
        blocos, entrada = [], n_faixas
        for saida in canais:
            blocos.append(nn.Sequential(
                nn.Conv1d(entrada, saida, nucleo, padding=nucleo // 2, bias=False),   # o BatchNorm já tem bias
                nn.BatchNorm1d(saida),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ))
            entrada = saida
        self.blocos = nn.Sequential(*blocos)
        self.dropout = nn.Dropout(dropout)
        self.saida = nn.Linear(entrada, n_classes)

    def forward(self, x):
        """x: (exemplos, quadros, faixas). Devolve os "logits"; a softmax só entra na previsão."""
        z = ((x - self.media) / self.desvio).transpose(1, 2)      # (exemplos, faixas, quadros)
        z = self.blocos(z).mean(dim=2)                             # um número por canal
        return self.saida(self.dropout(z))


def salvar(modelo, caminho, classes, config_features, hiper, metricas):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "versao": 1,
        "pesos": modelo.state_dict(),          # pesos, BatchNorm, média e desvio da entrada
        "classes": list(classes),
        "config_features": dict(config_features),
        "hiperparametros": dict(hiper),
        "metricas": metricas,
    }, caminho)


def carregar(caminho):
    """Monta a rede com os pesos gravados pelo treino.py. Devolve (modelo, pacote)."""
    pacote = torch.load(caminho, map_location="cpu", weights_only=True)
    h = pacote["hiperparametros"]
    modelo = CNNJarbas(h["n_faixas"], len(pacote["classes"]), h["canais"], h["nucleo"], h["dropout"])
    modelo.load_state_dict(pacote["pesos"])
    modelo.eval()
    return modelo, pacote
