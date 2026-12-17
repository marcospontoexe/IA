// O painel "Como eu ouvi": o som captado, o MFCC que entrou na rede e a resposta dela.
import { NOMES } from "./tela.js";

const $ = (id) => document.getElementById(id);
const AZUL = [51, 140, 237], MEIO = [58, 72, 76], VERMELHO = [235, 98, 99];      // abaixo da média, média, acima
const LIMITE = 9;                                // valor do MFCC em que a cor chega ao máximo
let atual = null;

/** dados: { audio, inicio, recorte, fs, passo, classes, classe, probabilidades, mfcc, quadros }. */
export function guardar(dados) {
  atual = dados;
  if (!$("painel-ouvi").hidden) desenhar();
}

export function desenhar() {
  $("ouvi-vazio").hidden = atual !== null;
  $("ouvi-figuras").hidden = atual === null;
  if (!atual) return;
  desenharOnda();
  desenharMfcc();
  desenharBarras();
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

function cor(valor) {
  const t = Math.min(Math.abs(valor) / LIMITE, 1), ponta = valor < 0 ? AZUL : VERMELHO;
  return MEIO.map((m, i) => Math.round(m + (ponta[i] - m) * t));
}

function desenharMfcc() {
  const { mfcc, quadros } = atual, n = mfcc.length / quadros;
  const ctx = tela2d($("mfcc"), quadros, n), imagem = ctx.createImageData(quadros, n);
  for (let q = 0; q < quadros; q++) {
    for (let k = 0; k < n; k++) {
      const p = 4 * ((n - 1 - k) * quadros + q);              // o primeiro coeficiente fica embaixo
      imagem.data.set([...cor(mfcc[q * n + k]), 255], p);
    }
  }
  ctx.putImageData(imagem, 0, 0);
}

function desenharBarras() {
  const { classes, classe, probabilidades } = atual;
  $("barras").replaceChildren(...classes.map((c, i) => {
    const linha = document.createElement("li"), porcento = 100 * probabilidades[i];
    linha.className = c === classe ? "escolhida" : "";
    const nome = document.createElement("span"), trilho = document.createElement("span"),
      barra = document.createElement("i"), valor = document.createElement("span");
    nome.textContent = NOMES[c];
    trilho.className = "trilho";
    barra.style.width = `${porcento}%`;
    trilho.append(barra);
    valor.textContent = porcento > 0 && porcento < 1 ? "<1%" : `${Math.round(porcento)}%`;
    linha.append(nome, trilho, valor);
    return linha;
  }));
}

/** Passar o mouse (ou o dedo) no MFCC mostra o valor do ponto. */
$("mfcc").addEventListener("pointermove", (e) => {
  if (!atual) return;
  const { mfcc, quadros, passo, fs } = atual, n = mfcc.length / quadros, area = e.target.getBoundingClientRect();
  const q = Math.min(quadros - 1, Math.max(0, Math.floor(((e.clientX - area.left) / area.width) * quadros)));
  const k = n - 1 - Math.min(n - 1, Math.max(0, Math.floor(((e.clientY - area.top) / area.height) * n)));
  const valor = mfcc[q * n + k].toLocaleString("pt-BR", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
  $("mfcc-dica").textContent = `${((q * passo) / fs).toLocaleString("pt-BR", { minimumFractionDigits: 2 })} s, coeficiente ${k + 1}: ${valor}`;
});
$("mfcc").addEventListener("pointerleave", () => { $("mfcc-dica").textContent = ""; });
