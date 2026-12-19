// Roda na linha de execução do áudio: junta o som do microfone e manda para a página.
class Microfone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.partes = new Float32Array(1024);
    this.n = 0;
  }

  process([[canal]]) {
    if (!canal) return true;
    this.partes.set(canal, this.n);
    this.n += canal.length;
    if (this.n >= this.partes.length) {
      this.port.postMessage(this.partes.slice());
      this.n = 0;
    }
    return true;
  }
}
registerProcessor("microfone", Microfone);
