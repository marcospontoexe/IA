// Do microfone até o recorte de 1,1 s que vai para a rede: a classe Escuta do jarbas.py.

const BLOCO = 512;                               // amostras (32 ms): o que o detector de voz exige
const MIN_FALA = 0.25;                           // s: fala mais curta é só um ruído, e o treino também descarta
const juntar = (partes) => {
  const tudo = new Float32Array(partes.reduce((n, p) => n + p.length, 0));
  let i = 0;
  for (const p of partes) { tudo.set(p, i); i += p.length; }
  return tudo;
};

export class Escuta {
  /** vad: DetectorDeVoz. info: modelo/jarbas.json. avisos: { aoComecar, aoDesistir, aoOuvir }. */
  constructor(vad, info, { aoComecar, aoDesistir, aoOuvir }) {
    Object.assign(this, { vad, aoComecar, aoDesistir, aoOuvir });
    const { fs, n_amostras } = info.config_features;
    this.nRecorte = n_amostras;
    this.nPre = Math.round(fs * info.pre_gravacao);
    this.minFala = MIN_FALA * fs;
    this.nCaptura = 1.5 * fs;                    // pré-gravação + 1 s: cobre o recorte com folga
    this.maxPre = Math.floor((0.5 * fs) / BLOCO) + 1;
    this.pre = [];
    this.captura = null;
    this.total = 0;
  }

  get capturando() {
    return this.captura !== null;
  }

  async alimentar(bloco) {
    const inicioDoBloco = this.total;
    const { inicio, duracao } = await this.vad.ouvir(bloco);
    this.total += bloco.length;
    if (!this.captura) {
      if (inicio === undefined) {
        this.pre.push(bloco);
        if (this.pre.length > this.maxPre) this.pre.shift();
        return;
      }
      const comeco = inicioDoBloco - this.pre.length * BLOCO;
      this.captura = [...this.pre, bloco];
      this.inicioDaFala = Math.max(inicio - comeco, 0);
      this.primeiraFala = true;
      this.aoComecar();
      return;
    }
    this.captura.push(bloco);
    const soRuido = this.primeiraFala && duracao <= this.minFala;
    if (duracao !== undefined) this.primeiraFala = false;      // as sílabas seguintes podem ser curtas
    if (soRuido) {                               // volta a esperar a palavra
      this.pre = this.captura.slice(-this.maxPre);
      this.captura = null;
      this.aoDesistir();
      return;
    }
    if (this.captura.length * BLOCO < this.nCaptura) return;
    const audio = juntar(this.captura);
    this.captura = null;
    this.pre = [];
    // o detector não é reiniciado: assim o fim da mesma palavra não vira outro comando
    await this.aoOuvir({ audio, inicio: this.inicioDaFala - this.nPre, recorte: this.recortar(audio, this.inicioDaFala) });
  }

  /** 1,1 s de áudio que começa 0,3 s antes da fala. */
  recortar(audio, inicioDaFala) {
    const inicio = inicioDaFala - this.nPre;
    const trecho = new Float32Array(this.nRecorte);
    trecho.set(audio.subarray(Math.max(inicio, 0), Math.max(inicio + this.nRecorte, 0)), Math.max(-inicio, 0));
    return trecho;
  }
}

/** Converte a taxa do microfone (em geral 48 ou 44,1 kHz) para 16 kHz, com o mesmo filtro do Python
 *  (o resample_poly do SciPy: sinc com janela de Kaiser, beta 5), mas aos poucos, conforme o som chega. */
export class Reamostrador {
  constructor(taxa, destino = 16000) {
    const mdc = (a, b) => (b ? mdc(b, a % b) : a);
    const g = mdc(taxa, destino);
    this.sobe = destino / g;
    this.desce = taxa / g;
    const maior = Math.max(this.sobe, this.desce);
    this.alcance = Math.floor((10 * maior) / this.sobe) + 1;     // amostras de entrada para cada lado
    const bessel = (x) => { let s = 1, t = 1; for (let k = 1; k < 30; k++) { t *= (x / (2 * k)) ** 2; s += t; } return s; };
    const h = (n) => {                                       // n: posição no filtro, na taxa multiplicada
      const r = n / (10 * maior);
      if (Math.abs(r) > 1) return 0;
      const x = (Math.PI * n) / maior;
      return (n === 0 ? 1 : Math.sin(x) / x) * bessel(5 * Math.sqrt(1 - r * r));
    };
    let soma = 0;
    for (let n = -10 * maior; n <= 10 * maior; n++) soma += h(n);
    this.fases = Array.from({ length: this.sobe }, (_, f) => Float64Array.from({ length: 2 * this.alcance + 1 },
      (_, i) => (this.sobe * h(f - (i - this.alcance) * this.sobe)) / soma));
    this.entrada = new Float32Array(this.alcance);           // silêncio antes da primeira amostra
    this.posicao = 0;                                        // próxima saída, na taxa multiplicada
  }

  converter(novo) {
    if (this.sobe === this.desce) return novo;
    this.entrada = juntar([this.entrada, novo]);
    const saida = [];
    for (;;) {
      const centro = Math.floor(this.posicao / this.sobe);
      if (centro + 2 * this.alcance >= this.entrada.length) break;
      const fase = this.fases[this.posicao % this.sobe];
      let soma = 0;
      for (let i = 0; i < fase.length; i++) soma += this.entrada[centro + i] * fase[i];
      saida.push(soma);
      this.posicao += this.desce;
    }
    const usadas = Math.floor(this.posicao / this.sobe);
    this.entrada = this.entrada.slice(usadas);
    this.posicao -= usadas * this.sobe;
    return Float32Array.from(saida);
  }
}

/** Corta uma sequência de pedaços de qualquer tamanho em blocos de 512 amostras. */
export class Blocos {
  constructor() { this.resto = new Float32Array(0); }
  *cortar(novo) {
    let dados = juntar([this.resto, novo]);
    for (; dados.length >= BLOCO; dados = dados.subarray(BLOCO)) yield dados.slice(0, BLOCO);
    this.resto = dados.slice();
  }
}

/** Abre o microfone e entrega blocos de 512 amostras a 16 kHz. Devolve a função que o desliga. */
export async function abrirMicrofone(aoReceber) {
  // os filtros do navegador ficam desligados porque o áudio do treino não passou por eles
  const fluxo = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  const contexto = new AudioContext();
  try {
    await contexto.audioWorklet.addModule(new URL("./microfone.worklet.js", import.meta.url));
    await contexto.resume();
  } catch (erro) {
    fluxo.getTracks().forEach((t) => t.stop());
    contexto.close();
    throw erro;
  }
  const no = new AudioWorkletNode(contexto, "microfone", {
    numberOfOutputs: 0, channelCount: 1, channelCountMode: "explicit", channelInterpretation: "speakers",
  });
  const reamostrador = new Reamostrador(contexto.sampleRate);
  const blocos = new Blocos();
  let fila = Promise.resolve(), ligado = true;
  no.port.onmessage = ({ data }) => {
    for (const bloco of blocos.cortar(reamostrador.converter(data))) {
      fila = fila.then(() => ligado && aoReceber(bloco)).catch(console.error);     // um bloco de cada vez, na ordem
    }
  };
  contexto.createMediaStreamSource(fluxo).connect(no);
  return () => {
    ligado = false;
    fluxo.getTracks().forEach((t) => t.stop());
    contexto.close();
  };
}
