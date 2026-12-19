// O áudio vira números: a tradução do features.py para JavaScript.
// As contas e a ordem delas precisam ser iguais às do Python, porque a rede foi treinada lá.
// A página testes/ compara os dois.

export class Features {
  /** config: o CONFIG do features.py, gravado em modelo/jarbas.json. ruido: o ruído fixo somado ao sinal. */
  constructor(config, ruido) {
    Object.assign(this, { c: config, ruido });
    this.quadros = 1 + Math.floor((config.n_amostras - config.janela) / config.passo);
    this.filtros = bancoDeFiltrosMel(config);
    this.hamming = Float64Array.from({ length: config.janela },
      (_, i) => 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (config.janela - 1)));
    this.fft = new FFT(config.nfft);
    const n = config.n_filtros;
    this.dct = Array.from({ length: config.n_mfcc }, (_, k) => Float64Array.from({ length: n },
      (_, i) => Math.sqrt((k ? 2 : 1) / n) * Math.cos((Math.PI * k * (2 * i + 1)) / (2 * n))));
  }

  /** Recorte de áudio a 16 kHz -> quadros x n_mfcc coeficientes, num vetor só (a entrada da rede). */
  calcular(audio) {
    const { c, quadros, filtros, hamming, fft } = this;
    const EPS = Number.EPSILON;

    // ruído fixo muito fraco (evita log de zero) e pré-ênfase, em precisão simples como no Python
    const sinal = new Float32Array(c.n_amostras);
    for (let i = 0; i < sinal.length; i++) sinal[i] = (audio[i] ?? 0) + this.ruido[i];
    const coef = Math.fround(c.pre_enfase);
    const enfatizado = new Float32Array(sinal.length);
    enfatizado[0] = sinal[0];
    for (let i = 1; i < sinal.length; i++) enfatizado[i] = sinal[i] - Math.fround(coef * sinal[i - 1]);

    const mfcc = new Float64Array(quadros * c.n_mfcc);
    const quadro = new Float64Array(c.nfft);
    const logMel = new Float64Array(c.n_filtros);
    for (let q = 0; q < quadros; q++) {
      quadro.fill(0);
      for (let i = 0; i < c.janela; i++) quadro[i] = enfatizado[q * c.passo + i] * hamming[i];
      const potencia = fft.potencia(quadro);
      let energia = 0;
      for (const p of potencia) energia += p;
      for (let f = 0; f < c.n_filtros; f++) {
        let soma = 0;
        const { inicio, pesos } = filtros[f];
        for (let i = 0; i < pesos.length; i++) soma += potencia[inicio + i] * pesos[i];
        logMel[f] = Math.log(Math.max(soma, EPS));
      }
      mfcc[q * c.n_mfcc] = Math.log(Math.max(energia, EPS));      // o 1º coeficiente é o log da energia
      for (let k = 1; k < c.n_mfcc; k++) {
        let soma = 0;
        for (let f = 0; f < c.n_filtros; f++) soma += logMel[f] * this.dct[k][f];
        mfcc[q * c.n_mfcc + k] = soma;
      }
    }

    // CMN: tira a média de cada coeficiente, o que reduz o efeito do volume e do microfone
    for (let k = 0; k < c.n_mfcc; k++) {
      let media = 0;
      for (let q = 0; q < quadros; q++) media += mfcc[q * c.n_mfcc + k];
      media /= quadros;
      for (let q = 0; q < quadros; q++) mfcc[q * c.n_mfcc + k] -= media;
    }
    return Float32Array.from(mfcc);
  }
}

/** Filtros triangulares igualmente espaçados na escala Mel. Guarda só a parte diferente de zero de cada um. */
function bancoDeFiltrosMel({ fs, nfft, n_filtros, freq_min, freq_max }) {
  const paraMel = (f) => 2595 * Math.log10(1 + f / 700);
  const paraHz = (m) => 700 * (10 ** (m / 2595) - 1);
  const [a, b] = [paraMel(freq_min), paraMel(freq_max)];
  const bins = Array.from({ length: n_filtros + 2 },
    (_, i) => Math.floor(((nfft + 1) * paraHz(a + ((b - a) * i) / (n_filtros + 1))) / fs));
  return Array.from({ length: n_filtros }, (_, j) => {
    const [esq, centro, dir] = bins.slice(j, j + 3);
    const pesos = Float64Array.from({ length: dir - esq }, (_, i) => {
      const bin = esq + i;
      return bin < centro ? (bin - esq) / (centro - esq) : (dir - bin) / (dir - centro);
    });
    return { inicio: esq, pesos };
  });
}

/** Transformada rápida de Fourier (base 2), só com o que o espectro de potência precisa. */
class FFT {
  constructor(n) {
    this.n = n;
    this.cos = Float64Array.from({ length: n / 2 }, (_, i) => Math.cos((2 * Math.PI * i) / n));
    this.sen = Float64Array.from({ length: n / 2 }, (_, i) => Math.sin((2 * Math.PI * i) / n));
    const bits = Math.log2(n);
    this.ordem = Uint32Array.from({ length: n }, (_, i) => {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      return r;
    });
  }

  potencia(x) {
    const { n, cos, sen, ordem } = this;
    const re = Float64Array.from(ordem, (i) => x[i]);
    const im = new Float64Array(n);
    for (let tam = 2; tam <= n; tam *= 2) {
      const meio = tam / 2, passo = n / tam;
      for (let i = 0; i < n; i += tam) {
        for (let j = 0; j < meio; j++) {
          const c = cos[j * passo], s = sen[j * passo], b = i + j + meio;
          const tr = re[b] * c + im[b] * s, ti = im[b] * c - re[b] * s;
          re[b] = re[i + j] - tr;
          im[b] = im[i + j] - ti;
          re[i + j] += tr;
          im[i + j] += ti;
        }
      }
    }
    return Float64Array.from({ length: n / 2 + 1 }, (_, i) => (re[i] ** 2 + im[i] ** 2) / n);
  }
}
