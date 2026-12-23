// O desenho da rede convolucional (CNN): a entrada, os três blocos, a média no tempo e a resposta de cada palavra.
// Os blocos têm 64, 96 e 128 filtros, e todos não cabem na tela. Aparecem 16 de cada um: os que mais
// reagiram e, no último bloco, os que mais pesaram na resposta.
import { NOMES } from "./tela.js";

const FILTROS = 16;                              // quantos filtros de cada bloco aparecem
const AZUL = [51, 140, 237], MEIO = [58, 72, 76], VERMELHO = [235, 98, 99];
const APAGADO = [31, 83, 92], ACESO = [255, 203, 82];
const TOPO = 58;                                 // px: espaço dos títulos

const misturar = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * Math.min(Math.max(t, 0), 1)));
const rgb = (cor) => `rgb(${cor})`;
const corDoSinal = (valor, limite) => misturar(MEIO, valor < 0 ? AZUL : VERMELHO, Math.abs(valor) / limite);
const decimal = (x, casas) => x.toLocaleString("pt-BR", { minimumFractionDigits: casas, maximumFractionDigits: casas });
const comSinal = (x, casas) => x.toLocaleString("pt-BR", { minimumFractionDigits: casas, maximumFractionDigits: casas, signDisplay: "exceptZero" });
const porcento = (p) => (p > 0 && p < 0.01 ? "<1%" : `${Math.round(100 * p)}%`);
const maiorDe = (lista) => lista.reduce((m, x) => Math.max(m, x), 1e-6);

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

/** Média no tempo da resposta de cada filtro de um bloco. */
function medias({ filtros, instantes, dados }) {
  return Array.from({ length: filtros }, (_, k) => dados.subarray(k * instantes, (k + 1) * instantes).reduce((s, x) => s + x, 0) / instantes);
}

const vencedora = ({ probabilidades }) => probabilidades.indexOf(Math.max(...probabilidades));

/** O quanto cada filtro do último bloco puxa a resposta para a palavra vencedora: o peso até ela menos a média
 *  dos pesos até todas as palavras. O que é igual para todas não muda a resposta, porque a softmax só compara. */
function puxoes(dados) {
  const { pesosSaida, classes } = dados, n = dados.blocos.at(-1).filtros, v = vencedora(dados);
  return Array.from({ length: n }, (_, k) => pesosSaida[v * n + k]
    - classes.reduce((soma, _, p) => soma + pesosSaida[p * n + k], 0) / classes.length);
}

/** O quanto cada instante do último bloco puxou a resposta para a palavra vencedora. A conta é exata, porque a
 *  rede tira a média no tempo antes da saída: a média destes valores, mais o bias da saída, é a nota da palavra
 *  em comparação com as outras. */
export function pesoDosInstantes(dados) {
  const { filtros, instantes, dados: z } = dados.blocos.at(-1), puxao = puxoes(dados);
  return Array.from({ length: instantes }, (_, t) => {
    let soma = 0;
    for (let k = 0; k < filtros; k++) soma += z[k * instantes + t] * puxao[k];
    return soma;
  });
}

/** Os quatro mapas do desenho. Cada um sabe o valor e a cor de um ponto (linha, instante). */
function montarMapas(dados) {
  const { entrada, quadros, frequencias, blocos } = dados, nF = frequencias.length;
  const mapas = [{
    nome: "Entrada", filtros: nF, instantes: quadros, linhas: Array.from({ length: nF }, (_, f) => nF - 1 - f),   // graves embaixo
    valor: (f, t) => entrada[t * nF + f], cor: (x) => corDoSinal(x, 3),
  }];
  blocos.forEach((bloco, b) => {
    const m = medias(bloco), ultimo = b === blocos.length - 1, puxao = ultimo ? puxoes(dados) : null;
    const linhas = maiores(ultimo ? m.map((x, k) => x * puxao[k]) : m, FILTROS);
    const valor = (k, t) => bloco.dados[k * bloco.instantes + t];
    const maximo = maiorDe(linhas.map((k) => maiorDe(bloco.dados.subarray(k * bloco.instantes, (k + 1) * bloco.instantes))));
    mapas.push({ nome: `Bloco ${b + 1}`, filtros: bloco.filtros, instantes: bloco.instantes, linhas, medias: m, valor,
      cor: (x) => misturar(APAGADO, ACESO, x / (0.8 * maximo)) });
  });
  return mapas;
}

function pintar({ linhas, instantes, valor, cor }) {
  const canvas = document.createElement("canvas");
  canvas.width = instantes;
  canvas.height = linhas.length;
  const ctx = canvas.getContext("2d"), imagem = ctx.createImageData(instantes, linhas.length);
  linhas.forEach((f, l) => {
    for (let t = 0; t < instantes; t++) imagem.data.set([...cor(valor(f, t)), 255], 4 * (l * instantes + t));
  });
  ctx.putImageData(imagem, 0, 0);
  return canvas.toDataURL();
}

/** Volta do ponto (linha, instante) de um bloco até a entrada: em cada passo, o trecho do mapa anterior que o
 *  filtro olhou e, dentro dele, o ponto mais forte. */
function trilha(mapas, b, linha, t, nucleo) {
  const passos = [], meio = (nucleo - 1) / 2;
  for (; b > 0; b--) {
    const antes = mapas[b - 1];
    const de = Math.max(0, 2 * t - meio), ate = Math.min(antes.instantes, 2 * t + 2 + meio);     // 2: o bloco junta os instantes de dois em dois
    passos.push({ b, linha, t, de, ate });
    let forte = -Infinity;
    antes.linhas.forEach((f, l) => {
      for (let i = de; i < ate; i++) if (antes.valor(f, i) > forte) { forte = antes.valor(f, i); linha = l; t = i; }
    });
  }
  return passos;
}

/** dados: a resposta de rede.js, mais { classes, fs, passo, nucleo }. dica: onde escrever os valores. */
export function desenharRede(svg, dica, dados) {
  const { probabilidades, classes, pesosSaida, fs, passo, nucleo, frequencias } = dados;
  const mapas = montarMapas(dados), ultimo = mapas.at(-1), nM = ultimo.filtros, venceu = vencedora(dados);
  const L = svg.parentElement.clientWidth, estreito = L < 760;
  if (L < 200) return;                           // janela pequena demais para o desenho

  // onde fica cada coisa. Na tela estreita, a média e a resposta descem para baixo dos mapas
  const alturaMapa = estreito ? 176 : 368, folga = estreito ? 14 : 34, topoSaida = estreito ? TOPO + alturaMapa + 48 + TOPO : TOPO;
  const xS = L - (estreito ? 156 : 190), xM = estreito ? 14 : xS - Math.max(130, 0.16 * L), larguraMapas = estreito ? L : xM - 40;
  const larguraMapa = (larguraMapas - folga * (mapas.length - 1)) / mapas.length, margem = estreito ? 14 : 17;
  const ALTURA = topoSaida + 368 + 26;
  mapas.forEach((m, i) => Object.assign(m, { x: i * (larguraMapa + folga), l: larguraMapa / m.instantes, a: alturaMapa / m.linhas.length }));
  const yM = (i) => topoSaida + ((i + 0.5) * 368) / FILTROS, yS = (i) => topoSaida + ((i + 0.5) * (368 + 26)) / classes.length;
  svg.setAttribute("viewBox", `0 0 ${L} ${ALTURA}`);
  svg.setAttribute("height", ALTURA);
  svg.classList.toggle("estreito", estreito);

  const titulos = criar("g", { class: "titulos" }), grupoMapas = criar("g", { class: "mapas" });
  const titulo = (x, y, ancora, nome, n) => titulos.append(
    criar("text", { x, y: y - 42, "text-anchor": ancora, class: "nome-camada" }, nome), criar("text", { x, y: y - 23, "text-anchor": ancora }, n));
  mapas.forEach((m, b) => {
    titulo(m.x, TOPO, "start", m.nome, `${m.filtros} × ${m.instantes}`);
    grupoMapas.append(criar("image", { href: pintar(m), x: m.x, y: TOPO, width: larguraMapa, height: alturaMapa, preserveAspectRatio: "none", "data-mapa": b }));
    titulos.append(criar("text", { x: m.x + larguraMapa / 2, y: TOPO + alturaMapa + 19, "text-anchor": "middle" }, "tempo →"));
  });
  titulo(estreito ? 0 : xM, topoSaida, estreito ? "start" : "middle", "Média", nM);
  titulo(L, topoSaida, "end", "Saída", `${classes.length} palavras`);

  // ligações da média até as palavras: as de peso maior por cima. A cor satura no peso que só 1% supera
  const limite = Float32Array.from(pesosSaida, Math.abs).sort()[Math.floor(0.99 * pesosSaida.length)];
  const ligacoes = ultimo.linhas.flatMap((k, i) => classes.map((_, s) => ({ peso: pesosSaida[s * nM + k], i, k, s })));
  ligacoes.sort((a, b) => Math.abs(a.peso) - Math.abs(b.peso));
  const grupoLigacoes = criar("g", { class: "ligacoes" });
  if (!estreito) ultimo.linhas.forEach((_, i) => titulos.append(criar("line", { x1: xM - 38, y1: yM(i), x2: xM, y2: yM(i), class: "fio-media" })));
  for (const { peso, i, k, s } of ligacoes) {
    const forca = Math.min(Math.abs(peso) / limite, 1);
    grupoLigacoes.append(criar("line", { x1: xM, y1: yM(i), x2: xS, y2: yS(s), stroke: rgb(corDoSinal(peso, limite)),
      "stroke-width": (0.8 + 1.4 * forca).toFixed(2), "stroke-opacity": (0.35 + 0.65 * forca).toFixed(2), "data-de": `m${k}`, "data-para": `s${s}` }));
  }

  // neurônios: quanto mais aceso, mais ativo
  const grupoNeuronios = criar("g", { class: "neuronios" });
  const neuronio = (id, x, y, r, cor, texto) => {
    const no = criar("g", { "data-id": id, "data-texto": texto });
    no.append(criar("circle", { cx: x, cy: y, r: 12, fill: "transparent" }), criar("circle", { cx: x, cy: y, r, fill: rgb(cor), class: "corpo-neuronio" }));
    grupoNeuronios.append(no);
    return no;
  };
  const maiorMedia = maiorDe(ultimo.linhas.map((k) => ultimo.medias[k]));
  ultimo.linhas.forEach((k, i) => neuronio(`m${k}`, xM, yM(i), 6.5, misturar(APAGADO, ACESO, ultimo.medias[k] / maiorMedia),
    `Filtro ${k + 1} do ${ultimo.nome.toLowerCase()}: média ${decimal(ultimo.medias[k], 2)}, peso ${comSinal(pesosSaida[venceu * nM + k], 2)} até “${NOMES[classes[venceu]]}”`));
  classes.forEach((c, s) => {
    const no = neuronio(`s${s}`, xS, yS(s), 8, misturar(APAGADO, ACESO, probabilidades[s]),
      `Saída “${NOMES[c]}”: ${(100 * probabilidades[s]).toLocaleString("pt-BR", { maximumFractionDigits: 1 })}%`);
    no.classList.add("palavra");
    if (s === venceu) no.classList.add("vencedora");
    no.append(criar("text", { x: xS + margem, y: yS(s) + 5 }, NOMES[c]), criar("text", { x: L, y: yS(s) + 5, "text-anchor": "end" }, porcento(probabilidades[s])));
  });

  const contornos = criar("g", { class: "contornos" });
  svg.replaceChildren(titulos, grupoMapas, contornos, grupoLigacoes, grupoNeuronios);
  svg.setAttribute("aria-label", `Desenho da rede neural. Chance de cada palavra: ${classes.map((c, s) => `${NOMES[c]} ${porcento(probabilidades[s])}`).join(", ")}.`);

  /** Contorna o ponto escolhido e, em cada mapa anterior, o trecho que gerou o ponto. */
  const contornar = (b, linha, t) => {
    contornos.replaceChildren();
    for (const p of trilha(mapas, b, linha, t, nucleo)) {
      const m = mapas[p.b], antes = mapas[p.b - 1];
      const x = m.x + p.t * m.l, y = TOPO + p.linha * m.a, direita = antes.x + p.ate * antes.l;
      for (const classe of ["borda", "traco"]) {
        contornos.append(
          criar("path", { class: classe, d: `M${direita} ${TOPO}L${x} ${y}M${direita} ${TOPO + alturaMapa}L${x} ${y + m.a}` }),
          criar("rect", { class: classe, x: antes.x + p.de * antes.l, y: TOPO, width: (p.ate - p.de) * antes.l, height: alturaMapa }),
          criar("rect", { class: classe, x, y, width: m.l, height: m.a }));
      }
    }
  };
  const contornoInicial = () => {                // o ponto do último bloco que mais puxou para a palavra vencedora
    const puxao = puxoes(dados);
    let melhor = [0, 0], forte = -Infinity;
    ultimo.linhas.forEach((k, l) => {
      for (let t = 0; t < ultimo.instantes; t++) {
        const x = ultimo.valor(k, t) * puxao[k];
        if (x > forte) { forte = x; melhor = [l, t]; }
      }
    });
    contornar(mapas.length - 1, ...melhor);
  };

  // apontar para um neurônio destaca as ligações dele; apontar para um mapa mostra o ponto e de onde ele veio
  const focar = (no) => {
    svg.classList.toggle("com-foco", no !== null);
    for (const linha of grupoLigacoes.children) {
      linha.classList.toggle("em-foco", no !== null && [linha.dataset.de, linha.dataset.para].includes(no.dataset.id));
    }
  };
  svg.onpointermove = (e) => {
    const no = e.target.closest("[data-id]"), b = Number(e.target.dataset.mapa ?? -1);
    focar(no);
    if (b < 0) {
      dica.textContent = no ? no.dataset.texto : "";
      return;
    }
    const m = mapas[b], area = e.target.getBoundingClientRect(), dentro = (x, n) => Math.min(n - 1, Math.max(0, Math.floor(x * n)));
    const t = dentro((e.clientX - area.left) / area.width, m.instantes), linha = dentro((e.clientY - area.top) / area.height, m.linhas.length);
    const f = m.linhas[linha], hora = `${decimal((t * 2 ** b * passo) / fs, 2)} s`;
    dica.textContent = b === 0 ? `Entrada: ${Math.round(frequencias[f]).toLocaleString("pt-BR")} Hz em ${hora}, valor ${comSinal(m.valor(f, t), 1)}`
      : `${m.nome}: filtro ${f + 1} em ${hora}, ativação ${decimal(m.valor(f, t), 1)}`;
    if (b > 0) contornar(b, linha, t);
  };
  svg.onpointerleave = () => {
    focar(null);
    dica.textContent = "";
    contornoInicial();
  };
  svg.onpointerleave();
}

export const explicacao = () =>
  `Cada filtro desliza no tempo procurando um padrão no mapa anterior: o contorno claro mostra o trecho que gerou um ponto. Aparecem ${FILTROS} filtros de cada bloco: os que mais reagiram e, no último, os que mais pesaram na resposta. Os números em cima de cada mapa são o total de filtros × instantes.`;
