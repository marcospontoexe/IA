"""A rede neural (MLP) e as funções para gravar e ler o arquivo do modelo.

Fica num módulo separado porque o treino.py e o jarbas.py precisam montar
exatamente a mesma rede: o treino.py grava os pesos e os bias, e o jarbas.py
monta a rede de novo e carrega esses valores.
"""
import torch
from torch import nn


class MLPJarbas(nn.Module):
    """Perceptron multicamadas: atributos MFCC -> camada oculta (ReLU) -> uma saída por classe.

    A padronização dos atributos (média e desvio do treino) fica dentro do modelo,
    como "buffers", para viajar junto com os pesos no mesmo arquivo.
    """

    def __init__(self, n_entradas, n_classes, n_ocultos=128, dropout=0.3):
        super().__init__()
        self.register_buffer("media", torch.zeros(n_entradas))
        self.register_buffer("desvio", torch.ones(n_entradas))
        self.camadas = nn.Sequential(
            nn.Linear(n_entradas, n_ocultos),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_ocultos, n_classes),
        )

    def forward(self, x):
        return self.camadas((x - self.media) / self.desvio)   # "logits"; softmax só na previsão


def salvar(modelo, caminho, classes, config_features, hiper, metricas):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "versao": 1,
        "pesos": modelo.state_dict(),          # pesos, bias, média e desvio
        "classes": list(classes),
        "config_features": dict(config_features),
        "hiperparametros": dict(hiper),
        "metricas": metricas,
    }, caminho)


def carregar(caminho):
    """Monta a rede com os pesos e bias gravados pelo treino.py. Devolve (modelo, pacote)."""
    pacote = torch.load(caminho, map_location="cpu", weights_only=True)
    h = pacote["hiperparametros"]
    modelo = MLPJarbas(h["n_entradas"], len(pacote["classes"]), h["n_ocultos"], h["dropout"])
    modelo.load_state_dict(pacote["pesos"])
    modelo.eval()
    return modelo, pacote
