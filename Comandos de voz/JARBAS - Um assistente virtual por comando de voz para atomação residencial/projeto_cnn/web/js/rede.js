// As duas redes neurais, rodando no navegador com o ONNX Runtime:
// - silero_vad.onnx diz, a cada 32 ms, se há alguém falando;
// - jarbas.onnx diz qual foi a palavra. Para trocar de rede, basta trocar esse arquivo.
import { Features } from "./features.js";

const BLOCOS = ["bloco1", "bloco2", "bloco3"];   // as respostas dos blocos de convolução, na ordem

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
let ort;

async function baixar(nome, tipo) {
  const resposta = await fetch(new URL(`../modelo/${nome}`, import.meta.url));
  if (!resposta.ok) throw new Error(`não achei modelo/${nome}`);
  return resposta[tipo]();
}

/** Baixa tudo e devolve { info, vad, classificar }. */
export async function carregar() {
  ort = await import(ORT + "ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;                  // o GitHub Pages não permite mais de uma linha de execução
  const [info, ruido, rede, silero] = await Promise.all([
    baixar("jarbas.json", "json"), baixar("ruido_fixo.bin", "arrayBuffer"),
    baixar("jarbas.onnx", "arrayBuffer"), baixar("silero_vad.onnx", "arrayBuffer"),
  ]);
  const sessaoRede = await ort.InferenceSession.create(rede);
  const sessaoVad = await ort.InferenceSession.create(silero);
  const features = new Features(info.config_features, new Float32Array(ruido));
  const formato = [1, features.quadros, info.config_features.n_faixas];
  const entradaDaRede = (valores) => ({ log_mel: new ort.Tensor("float32", valores, formato) });
  const { pesos_saida } = await sessaoRede.run(entradaDaRede(new Float32Array(formato[1] * formato[2])),
    ["pesos_saida"]);                            // os pesos não mudam: basta ler uma vez

  return {
    info,
    ruido: new Float32Array(ruido),
    vad: () => new DetectorDeVoz(sessaoVad, info.config_features.fs),

    /** Recorte de áudio -> a palavra, a confiança e o que o painel "Como eu ouvi" mostra. */
    async classificar(recorte) {
      const espectro = features.calcular(recorte);
      const saida = await sessaoRede.run(entradaDaRede(espectro), ["probabilidades", "entrada", ...BLOCOS]);
      const probabilidades = Array.from(saida.probabilidades.data);
      const i = probabilidades.indexOf(Math.max(...probabilidades));
      const confianca = probabilidades[i];
      const classe = confianca >= info.limiar ? info.classes[i] : "desconhecido";
      return {
        classe, confianca, probabilidades, espectro, quadros: features.quadros, entrada: saida.entrada.data,
        blocos: BLOCOS.map((nome) => ({ filtros: saida[nome].dims[1], instantes: saida[nome].dims[2], dados: saida[nome].data })),
        palpite: info.classes[i], frequencias: features.filtros.map((f) => f.hz), pesosSaida: pesos_saida.data,
      };
    },
  };
}

/** O VADIterator da biblioteca silero-vad, com os mesmos valores usados no jarbas.py. */
class DetectorDeVoz {
  constructor(sessao, fs) {
    Object.assign(this, { sessao, fs });
    this.estado = new ort.Tensor("float32", new Float32Array(256), [2, 1, 128]);
    this.contexto = new Float32Array(64);       // o modelo recebe também o fim do bloco anterior
    this.falando = false;
    this.amostras = 0;
    this.possivelFim = 0;
    this.ultimoFim = 0;
  }

  /** Bloco de 512 amostras -> { inicio } quando a fala começa, { duracao } quando termina, ou {}. Em amostras. */
  async ouvir(bloco) {
    const entrada = new Float32Array(this.contexto.length + bloco.length);
    entrada.set(this.contexto);
    entrada.set(bloco, this.contexto.length);
    const saida = await this.sessao.run({
      input: new ort.Tensor("float32", entrada, [1, entrada.length]),
      state: this.estado,
      sr: new ort.Tensor("int64", BigInt64Array.of(BigInt(this.fs)), []),
    });
    this.estado = saida.stateN;
    this.contexto = entrada.slice(-this.contexto.length);
    const chance = saida.output.data[0];

    const FALA = 0.5, SILENCIO = 0.35, MARGEM = 0.03 * this.fs, PAUSA = 0.1 * this.fs;
    this.amostras += bloco.length;
    if (chance >= FALA) {
      this.possivelFim = 0;
      if (!this.falando) {
        this.falando = true;
        this.comeco = this.amostras - bloco.length;
        return { inicio: Math.max(this.ultimoFim, this.comeco - MARGEM) };
      }
    } else if (chance < SILENCIO && this.falando) {
      this.possivelFim ||= this.amostras;
      if (this.amostras - this.possivelFim >= PAUSA) {
        const fim = this.possivelFim - bloco.length;
        this.ultimoFim = fim + MARGEM;
        this.possivelFim = 0;
        this.falando = false;
        return { duracao: fim - this.comeco };
      }
    }
    return {};
  }
}
