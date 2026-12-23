"""Leva a rede treinada para a página web: grava em web/modelo/ o que o navegador precisa.

  jarbas.onnx       a rede do treino.py em ONNX: entra o espectrograma log-Mel e saem as probabilidades.
                    Também saem a resposta de cada bloco e os pesos da saída, que a página usa no desenho
  jarbas.json       classes, limiar, parâmetros do features.py e acerto no teste pelo caminho do microfone
  ruido_fixo.bin    o ruído muito fraco que o features.py soma ao áudio
  silero_vad.onnx   o detector de voz, copiado da biblioteca silero-vad

Também grava web/testes/referencia.json, com a resposta do Python para cada gravação do
conjunto de teste. A página web/testes/ roda os mesmos áudios no navegador e compara.

Rode depois de cada treino:
  pip install onnx onnxscript
  python exportar_web.py
"""
import json
import shutil
from importlib import resources

import numpy as np
import onnx
import torch

import config as C
import features as F
import jarbas as J
import modelo as M
from audio_io import ler_wav

PASTA_WEB = C.PASTA_PROJETO / "web"
# O microfone entrega blocos de 32 ms, e a palavra pode começar em qualquer ponto de um bloco.
# Por isso o acerto ao vivo é a média de 8 alinhamentos, e não de um só.
DESLOCAMENTOS = range(0, J.BLOCO, 64)


class RedeDaPagina(torch.nn.Module):
    """A CNN com a softmax, devolvendo também o que aparece no desenho da rede."""

    def __init__(self, rede):
        super().__init__()
        self.rede = rede

    def forward(self, log_mel):
        entrada = (log_mel - self.rede.media) / self.rede.desvio       # (1, quadros, faixas)
        z, blocos = entrada.transpose(1, 2), []
        for bloco in self.rede.blocos:
            z = bloco(z)                                                # (1, filtros, instantes)
            blocos.append(z)
        probabilidades = torch.softmax(self.rede.saida(z.mean(dim=2)), dim=1)
        return probabilidades, entrada, *blocos, self.rede.saida.weight * 1.0


def exportar_rede(modelo, destino):
    """Grava a rede em ONNX e confere se ela responde igual ao PyTorch."""
    blocos = [f"bloco{i + 1}" for i in range(len(modelo.blocos))]
    saidas = ["probabilidades", "entrada", *blocos, "pesos_saida"]
    formato = (1, F.N_QUADROS, F.N_FAIXAS)
    torch.onnx.export(RedeDaPagina(modelo).eval(), (torch.zeros(formato),), destino, input_names=["log_mel"],
                      output_names=saidas, external_data=False, verbose=False)
    # o conversor anota em cada nó os caminhos dos arquivos deste computador: tira tudo
    rede = onnx.load(destino)
    g = rede.graph
    for parte in [rede, g, *g.node, *g.value_info, *g.input, *g.output, *g.initializer]:
        if hasattr(parte, "metadata_props"):
            del parte.metadata_props[:]
        parte.doc_string = ""
    onnx.checker.check_model(rede)
    onnx.save(rede, destino)
    if str(C.PASTA_PROJETO.home()).encode() in destino.read_bytes():
        raise SystemExit(f"{destino.name} ainda tem caminhos deste computador.")

    import onnxruntime
    x = np.random.default_rng(0).normal(0, 3, formato).astype(np.float32)
    resposta = dict(zip(saidas, onnxruntime.InferenceSession(str(destino)).run(saidas, {"log_mel": x})))
    with torch.no_grad():
        esperado = torch.softmax(modelo(torch.from_numpy(x)), dim=1).numpy()
    if not np.allclose(resposta["probabilidades"], esperado, atol=1e-5):
        raise SystemExit("A rede em ONNX não responde igual à do PyTorch.")
    assert resposta["pesos_saida"].shape == (len(esperado[0]), resposta[blocos[-1]].shape[1])


def blocos_do_teste(audio):
    """A gravação seguida de 1,5 s de ruído muito fraco, em blocos: a página faz a mesma conta."""
    silencio = 10 * np.resize(F._RUIDO_FIXO, int(1.5 * C.FS))
    x = np.concatenate([audio, silencio])
    return [x[i: i + J.BLOCO] for i in range(0, len(x) - J.BLOCO + 1, J.BLOCO)]


def ouvir(audio, reconhecedor):
    """Passa a gravação pelo mesmo caminho do microfone. Devolve a primeira palavra ouvida."""
    escuta = J.Escuta(reconhecedor.vad)
    for bloco in blocos_do_teste(audio):
        capturado = escuta.alimentar(bloco)
        if capturado:
            classe, confianca, _ = reconhecedor.classificar(*capturado)
            return classe, confianca
    return None, 0.0


def main():
    modelo, pacote = M.carregar(C.ARQUIVO_MODELO)
    if pacote["config_features"] != F.CONFIG:
        raise SystemExit("O modelo foi treinado com outros atributos. Rode preparar_dados.py e treino.py de novo.")
    destino = PASTA_WEB / "modelo"
    destino.mkdir(parents=True, exist_ok=True)

    exportar_rede(modelo, destino / "jarbas.onnx")
    F._RUIDO_FIXO.astype("<f4").tofile(destino / "ruido_fixo.bin")
    shutil.copyfile(resources.files("silero_vad.data") / "silero_vad_16k_op15.onnx", destino / "silero_vad.onnx")

    reconhecedor = J.Reconhecedor(C.ARQUIVO_MODELO)
    with np.load(C.PASTA_DADOS / "teste.npz") as teste:
        exemplos = list(zip(teste["y"].tolist(), teste["origem"].tolist()))
    referencia, ao_vivo = [], []
    for y, origem in exemplos:
        caminho, classe = C.PASTA_DATASET / origem, C.CLASSES[y]
        if not caminho.exists():                  # exemplo sintético: não tem arquivo
            continue
        audio = ler_wav(caminho)[0]
        ouvida, confianca = ouvir(audio, reconhecedor)
        if classe != "desconhecido":
            ao_vivo.append(np.mean([ouvir(audio[d:], reconhecedor)[0] == classe for d in DESLOCAMENTOS]))
        referencia.append({"arquivo": origem, "classe": classe, "python": ouvida, "confianca": round(confianca, 5)})
    (PASTA_WEB / "testes").mkdir(exist_ok=True)
    (PASTA_WEB / "testes" / "referencia.json").write_text(
        json.dumps(referencia, ensure_ascii=False, indent=1), encoding="utf-8")

    (destino / "jarbas.json").write_text(json.dumps({
        "classes": pacote["classes"], "limiar": pacote["metricas"]["limiar_confianca"],
        "pre_gravacao": C.PRE_GRAVACAO, "nucleo": pacote["hiperparametros"]["nucleo"],
        "config_features": F.CONFIG, "acerto_ao_vivo": float(np.mean(ao_vivo))},
        ensure_ascii=False, indent=2), encoding="utf-8")
    for arquivo in sorted(destino.iterdir()):
        print(f"{arquivo.stat().st_size / 1024:8.0f} KB  {arquivo.name}")
    print(f"referência: {len(referencia)} gravações de teste")
    print(f"acerto ao vivo nos {len(ao_vivo)} comandos do teste, pelo caminho do microfone: {np.mean(ao_vivo):.1%}")


if __name__ == "__main__":
    main()
