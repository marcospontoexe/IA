// O painel "Como eu ouvi": o som captado, o espectrograma que entrou na rede e a resposta dela.
import { desenharRede, explicacao, pesoDosInstantes } from "./desenho.js";

const $ = (id) => document.getElementById(id);
const AZUL = [51, 140, 237], MEIO = [58, 72, 76], VERMELHO = [235, 98, 99];      // abaixo da média, média, acima
const APAGADO = [31, 83, 92], ACESO = [255, 203, 82];
const LIMITE = 6;                                // valor do espectrograma em que a cor chega ao máximo
const misturar = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * Math.min(Math.max(t, 0), 1)));
let atual = null;

/** dados: o que escuta.js captou e o que rede.js respondeu, mais { fs, passo, classes, limiar, nucleo }. */
export function guardar(dados) {
  atual = dados;
  if (!$("painel-ouvi").hidden) desenhar();
}

export function desenhar() {
  $("ouvi-vazio").hidden = atual !== null;
  $("ouvi-figuras").hidden = atual === null;
  if (!atual) return;
  desenharOnda();
  desenharEspectro();
  desenharInstantes();
  $("rede-limiar").textContent = `A maior vence, se passar de ${Math.round(100 * atual.limiar)}%.`;
  $("rede-explicacao").textContent = explicacao();
  desenharRede($("rede"), $("rede-dica"), atual);
}

function tela2d(canvas, largura, altura) {
  canvas.width = largura;
  canvas.height = altura;
  return canvas.getContext("2d");
}

function desenharOnda() {
  const { audio, inicio, recorte } = atual;
  const onda = $("onda"), zoom = devicePixelRatio || 1;
  const L = Math.round(onda.clientWidth * zoom), A = Math.round(onda.clientHeight * zoom), ctx = tela2d(onda, L, A);
  const largura = Math.max(2, Math.round(3 * zoom)), passo = largura + Math.max(1, Math.round(2 * zoom));
  const estilo = getComputedStyle(document.documentElement);
  const pico = audio.reduce((m, x) => Math.max(m, Math.abs(x)), 1e-4);
  const x0 = (inicio / audio.length) * L, x1 = ((inicio + recorte.length) / audio.length) * L;
  ctx.fillStyle = estilo.getPropertyValue("--noite-clara");
  ctx.fillRect(x0, 0, x1 - x0, A);
  for (let x = 0; x < L; x += passo) {
    const de = Math.floor((x / L) * audio.length), ate = Math.min(audio.length, Math.floor(((x + passo) / L) * audio.length));
    let forte = 0;
    for (let i = de; i < ate; i++) forte = Math.max(forte, Math.abs(audio[i]));
    const h = Math.max((forte / pico) * (A - 16 * zoom), 2);
    ctx.fillStyle = estilo.getPropertyValue(x >= x0 && x < x1 ? "--aceso" : "--linha");
    ctx.fillRect(x, (A - h) / 2, largura, h);
  }
}

function desenharEspectro() {
  const { espectro, quadros } = atual, n = espectro.length / quadros;
  const ctx = tela2d($("espectro"), quadros, n), imagem = ctx.createImageData(quadros, n);
  for (let q = 0; q < quadros; q++) {
    for (let f = 0; f < n; f++) {
      const valor = espectro[q * n + f], cor = misturar(MEIO, valor < 0 ? AZUL : VERMELHO, Math.abs(valor) / LIMITE);
      imagem.data.set([...cor, 255], 4 * ((n - 1 - f) * quadros + q));        // os graves ficam embaixo
    }
  }
  ctx.putImageData(imagem, 0, 0);
}

/** A faixa embaixo do espectrograma, na mesma escala de tempo: quanto mais acesa, mais aquele instante pesou. */
function desenharInstantes() {
  const { quadros } = atual, pesos = pesoDosInstantes(atual), maior = Math.max(...pesos, 1e-6);
  const cada = 2 ** atual.blocos.length;         // cada bloco junta os instantes de dois em dois
  const ctx = tela2d($("instantes"), quadros, 1);
  ctx.fillStyle = `rgb(${APAGADO})`;
  ctx.fillRect(0, 0, quadros, 1);
  pesos.forEach((peso, t) => {
    ctx.fillStyle = `rgb(${misturar(APAGADO, ACESO, peso / maior)})`;
    ctx.fillRect(t * cada, 0, cada, 1);
  });
}

addEventListener("resize", () => { if (atual && !$("painel-ouvi").hidden) desenhar(); });

/** Passar o mouse (ou o dedo) no espectrograma mostra o valor do ponto. */
$("espectro").addEventListener("pointermove", (e) => {
  if (!atual) return;
  const { espectro, quadros, passo, fs, frequencias } = atual, n = frequencias.length, area = e.target.getBoundingClientRect();
  const q = Math.min(quadros - 1, Math.max(0, Math.floor(((e.clientX - area.left) / area.width) * quadros)));
  const f = n - 1 - Math.min(n - 1, Math.max(0, Math.floor(((e.clientY - area.top) / area.height) * n)));
  const valor = espectro[q * n + f].toLocaleString("pt-BR", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
  $("espectro-dica").textContent = `${((q * passo) / fs).toLocaleString("pt-BR", { minimumFractionDigits: 2 })} s, ${Math.round(frequencias[f]).toLocaleString("pt-BR")} Hz: ${valor}`;
});
$("espectro").addEventListener("pointerleave", () => { $("espectro-dica").textContent = ""; });
