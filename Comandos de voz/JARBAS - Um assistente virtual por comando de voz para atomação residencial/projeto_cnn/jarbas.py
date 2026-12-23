"""JARBAS: ouve o microfone, reconhece os comandos e executa a ação. Funciona sem internet.

Fluxo de cada fala:
  microfone (sounddevice, blocos de 32 ms)
  -> VAD em tempo real (Silero): marca a amostra em que a fala começa
  -> guarda 0,5 s de áudio anterior (pré-gravação) + 1 s seguinte
  -> segmentador.recortar: o MESMO recorte usado no treino (1,1 s, começando 0,3 s antes da fala)
  -> features.extrair_log_mel: o MESMO espectrograma log-Mel usado no treino
  -> CNN com os pesos gravados pelo treino.py -> classe + confiança

Máquina de estados: em repouso, o JARBAS espera ouvir "Jarbas". Acordado, espera um
aparelho e uma ação (ligue/desligue), em qualquer ordem, por até 8 s. Abaixo do limiar
de confiança escolhido no treino, a resposta vira "desconhecido".

Uso:
  python jarbas.py                          # microfone padrão
  python jarbas.py --listar-dispositivos    # mostra os microfones disponíveis
  python jarbas.py --dispositivo 3          # usa outro microfone
  python jarbas.py --wav arquivo.wav        # só classifica um arquivo e sai
  python jarbas.py --simular arquivo.wav    # passa um arquivo pelo mesmo fluxo do microfone
  python jarbas.py --mqtt 192.168.0.10      # também publica "tv_ligue" no tópico "jarbas"
"""
import argparse
from collections import deque

import numpy as np
import torch

import config as C
import features as F
import modelo as M
import segmentador as S
from audio_io import blocos_de_arquivo, blocos_do_microfone, ler_wav, listar_dispositivos

BLOCO = 512                                  # amostras por bloco (32 ms): o que o Silero VAD exige a 16 kHz
BLOCOS_PRE = int(0.5 * C.FS / BLOCO) + 1     # 0,5 s guardados antes do início detectado
N_CAPTURA = int(1.5 * C.FS)                  # pré-gravação + 1 s: cobre o recorte de 1,1 s com folga
PRAZO_ACORDADO = 8.0                         # s
MARGEM_VAD = int(0.03 * C.FS)                # 30 ms que o VADIterator acrescenta a cada lado da fala
MIN_FALA = int(0.25 * C.FS)                  # fala mais curta é descartada, como o Silero faz no treino


class Reconhecedor:
    """Carrega a rede gravada pelo treino.py e classifica um trecho de áudio."""

    def __init__(self, caminho, limiar=None):
        self.modelo, pacote = M.carregar(caminho)
        if pacote["config_features"] != F.CONFIG:
            raise SystemExit("O modelo foi treinado com outros atributos. Rode preparar_dados.py e treino.py de novo.")
        self.classes = pacote["classes"]
        self.limiar = pacote["metricas"].get("limiar_confianca", 0.5) if limiar is None else limiar
        self.vad = S.carregar_vad()

    def classificar(self, audio, inicio_fala=None):
        """Devolve (classe, confiança, probabilidades por classe).

        Com `inicio_fala` (amostra marcada pelo VAD em tempo real), recorta a partir dela.
        Sem ele (um arquivo .wav inteiro), o VAD procura a fala no áudio, como no preparar_dados.py.
        """
        if inicio_fala is None:
            recorte, _ = S.recortar_fala(audio, self.vad)
        else:
            recorte = S.recortar(audio, inicio_fala)
        x = torch.from_numpy(F.extrair_log_mel(recorte))[None]
        with torch.no_grad():
            p = torch.softmax(self.modelo(x), dim=1)[0].numpy()
        i = int(p.argmax())
        classe = self.classes[i] if p[i] >= self.limiar else "desconhecido"
        return classe, float(p[i]), p


class Escuta:
    """Recebe blocos do microfone e devolve ~1,5 s de áudio cada vez que alguém começa a falar."""

    def __init__(self, vad=None):
        from silero_vad import VADIterator
        self.vad = VADIterator(vad or S.carregar_vad(), sampling_rate=C.FS, threshold=0.5, min_silence_duration_ms=100)
        self.pre = deque(maxlen=BLOCOS_PRE)
        self.captura = None
        self.inicio_fala = 0                # posição do início da fala dentro da captura
        self.comeco_fala = None             # a mesma posição, contada desde que o programa começou
        self.total = 0                      # amostras já entregues ao VAD (ele nunca é reiniciado)

    def alimentar(self, bloco):
        """Devolve None ou (áudio capturado, posição nele do início da fala marcado pelo VAD)."""
        inicio_do_bloco = self.total
        evento = self.vad(torch.from_numpy(bloco))
        self.total += len(bloco)
        if self.captura is None:
            if evento and "start" in evento:
                comeco_da_captura = inicio_do_bloco - sum(len(b) for b in self.pre)
                self.captura = list(self.pre) + [bloco]
                self.inicio_fala = max(evento["start"] - comeco_da_captura, 0)
                self.comeco_fala = evento["start"]
            else:
                self.pre.append(bloco)
            return None
        if evento and "end" in evento and self.comeco_fala is not None:
            fala = evento["end"] - self.comeco_fala - 2 * MARGEM_VAD
            self.comeco_fala = None
            if fala <= MIN_FALA:             # foi só um ruído curto: volta a esperar a palavra
                self.pre.extend(self.captura + [bloco])
                self.captura = None
                return None
        self.captura.append(bloco)
        if sum(len(b) for b in self.captura) < N_CAPTURA:
            return None
        audio = np.concatenate(self.captura)
        self.captura = None
        self.pre.clear()
        # O VAD NÃO é reiniciado aqui: se a palavra ainda não acabou, ele só avisa um
        # novo início depois de um silêncio. Assim o final da mesma palavra não vira outro comando.
        return audio, self.inicio_fala


class Assistente:
    """Máquina de estados: repouso -> (ouviu "jarbas") -> acordado -> aparelho + ação -> repouso."""

    def __init__(self, publicar=None):
        self.publicar = publicar
        self.dormir()

    def dormir(self):
        self.estado, self.aparelho, self.acao, self.desde = "repouso", None, None, 0.0

    def ouvir(self, classe, agora):
        mensagens = []
        if self.estado == "acordado" and agora - self.desde > PRAZO_ACORDADO:
            mensagens.append("(tempo esgotado: voltando ao repouso)")
            self.dormir()
        if self.estado == "repouso":
            if classe == "jarbas":
                self.estado, self.desde = "acordado", agora
                mensagens.append("JARBAS: Pois não? Diga o aparelho e 'ligue' ou 'desligue'.")
            return mensagens
        if classe in C.APARELHOS:
            self.aparelho = classe
        elif classe in C.ACOES:
            self.acao = classe
        elif classe == "jarbas":
            self.desde = agora
        else:
            mensagens.append("JARBAS: Não entendi, repita por favor.")
        if self.aparelho and self.acao:
            mensagens.append(f"JARBAS: >>> {self.aparelho.upper()}: {self.acao.upper()} <<<")
            if self.publicar:
                self.publicar(f"{self.aparelho}_{self.acao}")
            self.dormir()
        return mensagens


def criar_publicador(host, topico):
    try:
        import paho.mqtt.publish as publicar_mqtt
        from paho.mqtt import MQTTException
    except ImportError:
        raise SystemExit("Para usar --mqtt instale o paho-mqtt: pip install paho-mqtt")

    def publicar(mensagem):
        try:
            publicar_mqtt.single(topico, mensagem, hostname=host)
            print(f"        (MQTT: '{mensagem}' publicado em {host}, tópico '{topico}')")
        except (OSError, MQTTException) as erro:      # broker desligado, endereço errado ou acesso negado
            print(f"        (MQTT falhou: {erro})")
    return publicar


def rodar(fonte, reconhecedor, assistente):
    escuta, amostras = Escuta(), 0
    for bloco in fonte:
        amostras += len(bloco)
        capturado = escuta.alimentar(bloco)
        if capturado is None:
            continue
        audio, inicio_fala = capturado
        agora = amostras / C.FS
        classe, confianca, _ = reconhecedor.classificar(audio, inicio_fala)
        print(f"[{agora:6.1f} s] ouvi: {classe:16s} (confiança {confianca:.0%})")
        for mensagem in assistente.ouvir(classe, agora):
            print("        " + mensagem)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default=str(C.ARQUIVO_MODELO))
    parser.add_argument("--limiar", type=float, help="limiar de confiança (padrão: o escolhido no treino)")
    parser.add_argument("--dispositivo", type=int, help="número do microfone (veja --listar-dispositivos)")
    parser.add_argument("--listar-dispositivos", action="store_true")
    parser.add_argument("--wav", help="classifica um arquivo .wav e sai")
    parser.add_argument("--simular", help="passa um .wav pelo mesmo fluxo do microfone")
    parser.add_argument("--mqtt", help="endereço do broker MQTT (opcional)")
    parser.add_argument("--topico", default="jarbas")
    args = parser.parse_args()

    if args.listar_dispositivos:
        listar_dispositivos()
        return
    reconhecedor = Reconhecedor(args.modelo, args.limiar)
    if args.wav:
        audio, problema = ler_wav(args.wav)
        if audio is None:
            raise SystemExit(f"Não consegui ler {args.wav}: {problema}")
        classe, confianca, p = reconhecedor.classificar(audio)
        print(f"{args.wav}: {classe} (confiança {confianca:.0%})")
        for i in np.argsort(p)[::-1][:3]:
            print(f"    {reconhecedor.classes[i]:16s} {p[i]:.1%}")
        return
    assistente = Assistente(criar_publicador(args.mqtt, args.topico) if args.mqtt else None)
    print(f"limiar de confiança: {reconhecedor.limiar:.2f}")
    if args.simular:
        audio, problema = ler_wav(args.simular)
        if audio is None:
            raise SystemExit(f"Não consegui ler {args.simular}: {problema}")
        rodar(blocos_de_arquivo(audio, BLOCO), reconhecedor, assistente)
        return
    print("Ouvindo… diga 'Jarbas' (Ctrl+C para sair)")
    try:
        rodar(blocos_do_microfone(args.dispositivo, BLOCO), reconhecedor, assistente)
    except KeyboardInterrupt:
        print("\nAté logo!")


if __name__ == "__main__":
    main()
