// O desenho da rede neural (MLP): entrada, camada oculta e saída, com a resposta de cada palavra.
// A rede tem 181 mil ligações, e todas não cabem na tela. Aparecem as entradas e os neurônios
// ocultos que mais influenciaram a resposta, e a cor de cada ligação é o peso sináptico dela.
import { NOMES } from "./tela.js";

const ENTRADAS = 14, OCULTOS = 16;               // quantos neurônios de cada camada aparecem
const AZUL = [51, 140, 237], MEIO = [58, 72, 76], VERMELHO = [235, 98, 99];
const APAGADO = [31, 83, 92], ACESO = [255, 203, 82];
const ALTURA = 452, TOPO = 58;                   // px

const misturar = (a, b, t) => `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * Math.min(Math.max(t, 0), 1)))})`;
const corDoSinal = (valor, limite) => misturar(MEIO, valor < 0 ? AZUL : VERMELHO, Math.abs(valor) / limite);
const numero = (x, casas) => x.toLocaleString("pt-BR", { minimumFractionDigits: casas, maximumFractionDigits: casas, signDisplay: "exceptZero" });
export const porcento = (p) => (p > 0 && p < 0.01 ? "<1%" : `${Math.round(100 * p)}%`);

function criar(tipo, atributos, texto) {
  const no = document.createElementNS("http://www.w3.org/2000/svg", tipo);
  for (const [nome, valor] of Object.entries(atributos)) no.setAttribute(nome, valor);
  if (texto !== undefined) no.textContent = texto;
  return no;
}

/** Os n índices de maior valor absoluto, na ordem em que estão na camada. */
function maiores(valores, n) {
  return Array.from(valores.keys()).sort((a, b) => Math.abs(valores[b]) - Math.abs(valores[a])).slice(0, n).sort((a, b) => a - b);
}

/** Peso que só 1% das ligações da camada supera: nele a cor chega ao máximo. */
const limites = new WeakMap();
function limiteDaCor(pesos) {
  if (!limites.has(pesos)) limites.set(pesos, Float32Array.from(pesos, Math.abs).sort()[Math.floor(0.99 * pesos.length)]);
  return limites.get(pesos);
}

/** Escolhe o que desenhar: o quanto cada neurônio somou ou tirou da palavra vencedora. */
function escolher({ entrada, oculta, pesosOculta, pesosSaida, probabilidades }) {
  const nE = entrada.length, nO = oculta.length;
  const vencedora = probabilidades.indexOf(Math.max(...probabilidades));
  const ocultos = maiores(oculta.map((h, j) => h * pesosSaida[vencedora * nO + j]), OCULTOS);
  const influencia = entrada.map((x, i) => x * ocultos.reduce(
    (soma, j) => soma + (oculta[j] > 0 ? pesosOculta[j * nE + i] * pesosSaida[vencedora * nO + j] : 0), 0));
  return { vencedora, ocultos, entradas: maiores(influencia, ENTRADAS) };
}

/** dados: a resposta de rede.js, mais { classes, fs, passo, quadros }. dica: onde escrever os valores. */
export function desenharRede(svg, dica, dados) {
  const { entrada, oculta, pesosOculta, pesosSaida, probabilidades, classes, fs, passo, quadros } = dados;
  const { vencedora, ocultos, entradas } = escolher(dados);
  const nE = entrada.length, nO = oculta.length;
  const L = svg.parentElement.clientWidth, estreito = L < 560;
  const xE = estreito ? 14 : 60, xS = L - (estreito ? 156 : 190), xO = (xE + xS) / 2, margem = estreito ? 14 : 17;
  const coluna = (n, resto) => (i) => TOPO + ((i + 0.5) * (ALTURA - TOPO - (resto ? 26 : 0))) / n;
  const yE = coluna(entradas.length, true), yO = coluna(ocultos.length, true), yS = coluna(classes.length, false);
  svg.setAttribute("viewBox", `0 0 ${L} ${ALTURA}`);
  svg.setAttribute("height", ALTURA);
  svg.classList.toggle("estreito", estreito);

  // ligações: as de peso maior por cima
  const limE = limiteDaCor(pesosOculta), limS = limiteDaCor(pesosSaida);
  const ligacoes = [];
  ocultos.forEach((j, b) => {
    entradas.forEach((i, a) => ligacoes.push({ peso: pesosOculta[j * nE + i], lim: limE, p: [xE, yE(a), xO, yO(b)], de: `e${i}`, para: `o${j}` }));
    classes.forEach((_, s) => ligacoes.push({ peso: pesosSaida[s * nO + j], lim: limS, p: [xO, yO(b), xS, yS(s)], de: `o${j}`, para: `s${s}` }));
  });
  ligacoes.sort((a, b) => Math.abs(a.peso) / a.lim - Math.abs(b.peso) / b.lim);
  const grupoLigacoes = criar("g", { class: "ligacoes" });
  for (const { peso, lim, p: [x1, y1, x2, y2], de, para } of ligacoes) {
    const forca = Math.min(Math.abs(peso) / lim, 1);
    grupoLigacoes.append(criar("line", { x1, y1, x2, y2, stroke: corDoSinal(peso, lim),
      "stroke-width": (0.8 + 1.4 * forca).toFixed(2), "stroke-opacity": (0.35 + 0.65 * forca).toFixed(2), "data-de": de, "data-para": para }));
  }

  // neurônios: a cor da entrada é o valor dela; na oculta e na saída, quanto mais aceso, mais ativo
  const grupoNeuronios = criar("g", { class: "neuronios" });
  const neuronio = (id, x, y, r, cor, texto) => {
    const no = criar("g", { "data-id": id, "data-texto": texto });
    no.append(criar("circle", { cx: x, cy: y, r: 12, fill: "transparent" }), criar("circle", { cx: x, cy: y, r, fill: cor, class: "corpo-neuronio" }));
    grupoNeuronios.append(no);
    return no;
  };
  const nCoef = nE / quadros;
  entradas.forEach((i, a) => neuronio(`e${i}`, xE, yE(a), 6.5, corDoSinal(entrada[i], 3),
    `Entrada: coeficiente ${(i % nCoef) + 1} em ${((Math.floor(i / nCoef) * passo) / fs).toLocaleString("pt-BR", { minimumFractionDigits: 2 })} s, valor ${numero(entrada[i], 1)}`));
  const maisAtivo = Math.max(...oculta, 1e-6);
  ocultos.forEach((j, b) => neuronio(`o${j}`, xO, yO(b), 6.5, misturar(APAGADO, ACESO, oculta[j] / maisAtivo),
    `Neurônio oculto ${j + 1}: ativação ${oculta[j].toLocaleString("pt-BR", { maximumFractionDigits: 1 })}, peso ${numero(pesosSaida[vencedora * nO + j], 2)} até “${NOMES[classes[vencedora]]}”`));
  classes.forEach((c, s) => {
    const no = neuronio(`s${s}`, xS, yS(s), 8, misturar(APAGADO, ACESO, probabilidades[s]),
      `Saída “${NOMES[c]}”: ${(100 * probabilidades[s]).toLocaleString("pt-BR", { maximumFractionDigits: 1 })}%`);
    no.classList.add("palavra");
    if (s === vencedora) no.classList.add("vencedora");
    no.append(criar("text", { x: xS + margem, y: yS(s) + 5 }, NOMES[c]), criar("text", { x: L, y: yS(s) + 5, "text-anchor": "end" }, porcento(probabilidades[s])));
  });

  const titulos = criar("g", { class: "titulos" });
  const titulo = (x, ancora, nome, n) => titulos.append(criar("text", { x, y: 16, "text-anchor": ancora, class: "nome-camada" }, nome), criar("text", { x, y: 35, "text-anchor": ancora }, n));
  titulo(estreito ? -8 : 0, "start", estreito ? "Entrada" : "Camada de entrada", estreito ? nE : `${nE} números`);
  titulo(xO, "middle", estreito ? "Oculta" : "Camada oculta", estreito ? nO : `${nO} neurônios`);
  titulo(L, "end", estreito ? "Saída" : "Camada de saída", estreito ? classes.length : `${classes.length} palavras`);
  for (const x of [xE, xO]) titulos.append(criar("text", { x, y: ALTURA - 6, "text-anchor": "middle", class: "reticencias" }, "⋮"));

  svg.replaceChildren(grupoLigacoes, grupoNeuronios, titulos);
  svg.setAttribute("aria-label", `Desenho da rede neural. Chance de cada palavra: ${classes.map((c, s) => `${NOMES[c]} ${porcento(probabilidades[s])}`).join(", ")}.`);

  // apontar para um neurônio destaca as ligações dele e mostra os valores
  const focar = (no) => {
    svg.classList.toggle("com-foco", no !== null);
    for (const linha of grupoLigacoes.children) {
      linha.classList.toggle("em-foco", no !== null && [linha.dataset.de, linha.dataset.para].includes(no.dataset.id));
    }
    dica.textContent = no ? no.dataset.texto : "";
  };
  svg.onpointerover = (e) => focar(e.target.closest("[data-id]"));
  svg.onpointerleave = () => focar(null);
  focar(null);
}

export const tamanhos = ({ entrada, oculta, classes }) =>
  `A rede tem ${entrada.length} entradas, ${oculta.length} neurônios ocultos e ${classes.length} saídas. O desenho mostra as ${ENTRADAS} entradas e os ${OCULTOS} neurônios ocultos que mais influenciaram a resposta. A cor de cada ligação é o peso sináptico dela.`;
