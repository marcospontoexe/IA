// Tudo o que muda na tela quando o JARBAS ouve algo: rosto, legenda, palavras possíveis e casa.
import { ACOES, APARELHOS, PRAZO } from "./assistente.js";

const $ = (id) => document.getElementById(id);

export const NOMES = {
  jarbas: "Jarbas", ligue: "ligue", desligue: "desligue", musica: "música", sala: "sala", quarto: "quarto",
  cozinha: "cozinha", "ar-condicionado": "ar-condicionado", tv: "TV", cafe: "café", desconhecido: "outra palavra",
};

const PRONTO = {
  tv: ["TV ligada.", "TV desligada."],
  cafe: ["Cafeteira ligada.", "Cafeteira desligada."],
  musica: ["Música tocando.", "Música desligada."],
  sala: ["Luz da sala acesa.", "Luz da sala apagada."],
  quarto: ["Luz do quarto acesa.", "Luz do quarto apagada."],
  cozinha: ["Luz da cozinha acesa.", "Luz da cozinha apagada."],
  "ar-condicionado": ["Ar-condicionado ligado.", "Ar-condicionado desligado."],
};

const VOLTA_AO_REPOUSO = { executou: 4500, esgotou: 3500, dormindo: 3500 };   // ms com a resposta na tela
let relogio = 0;

function legenda(principal, apoio, palavras = []) {
  $("fala").textContent = principal;
  $("apoio").textContent = apoio;
  $("palavras").replaceChildren(...palavras.map((p) => {
    const item = document.createElement("li");
    item.textContent = NOMES[p];
    return item;
  }));
}

function rosto(estado) {
  document.body.dataset.estado = estado;
}

function barra(ligada) {
  const tempo = $("tempo");
  tempo.classList.remove("correndo");
  if (!ligada) return;
  void tempo.offsetWidth;                       // reinicia a animação da barra
  tempo.style.setProperty("--prazo", `${PRAZO}s`);
  tempo.classList.add("correndo");
}

export function repouso() {
  clearTimeout(relogio);
  rosto("repouso");
  barra(false);
  legenda("Diga “Jarbas” para me acordar.", "Estou dormindo, mas com um ouvido ligado.");
}

export function desligado() {
  clearTimeout(relogio);
  rosto("desligado");
  barra(false);
  legenda("Oi, eu sou o Jarbas.", "Cuido desta casa e entendo 10 palavras. Ligue o microfone e fale comigo.");
}

/** Frase que pede o que ainda falta para completar o comando. */
function pedir({ aparelho, acao }, abertura) {
  if (aparelho) legenda(abertura ?? `${maiuscula(NOMES[aparelho])}: ligue ou desligue?`,
    abertura ? `${maiuscula(NOMES[aparelho])}: falta dizer se eu ligo ou desligo.` : "Diga o que eu faço.", ACOES);
  else if (acao) legenda(abertura ?? `${acao === "ligue" ? "Ligar" : "Desligar"} o quê?`, "Diga um destes:", APARELHOS);
  else legenda(abertura ?? "Pois não?", "Diga um destes, espere um instante e diga “ligue” ou “desligue”:", APARELHOS);
}

const maiuscula = (s) => s[0].toUpperCase() + s.slice(1);

/** Mostra na tela o que a máquina de estados devolveu. */
export function mostrar(evento) {
  clearTimeout(relogio);
  switch (evento.tipo) {
    case "acordou":
      rosto("acordado");
      barra(true);
      pedir({});
      break;
    case "esperando":
      rosto("atento");
      barra(true);
      pedir(evento);
      break;
    case "nao-entendeu":
      rosto("confuso");
      pedir(evento, "Não entendi. Pode repetir?");
      break;
    case "executou": {
      const ligou = evento.acao === "ligue";
      rosto("feliz");
      barra(false);
      legenda(PRONTO[evento.aparelho][ligou ? 0 : 1], "Para outro comando, diga “Jarbas” de novo.");
      casa(evento.aparelho, ligou);
      break;
    }
    case "esgotou":
      rosto("bocejo");
      barra(false);
      legenda("Ninguém falou mais nada.", "Vou voltar a dormir.");
      break;
    case "dormindo":
      if (evento.classe === "desconhecido") break;
      rosto("espiando");
      legenda(`Ouvi “${NOMES[evento.classe]}”, mas estou dormindo.`, "Diga “Jarbas” primeiro.");
      break;
  }
  if (evento.tipo in VOLTA_AO_REPOUSO) relogio = setTimeout(repouso, VOLTA_AO_REPOUSO[evento.tipo]);
}

/** Acende ou apaga um item da casa e o nome dele na lista abaixo do desenho. */
function casa(aparelho, ligado) {
  document.querySelector(`.casa [data-aparelho="${aparelho}"]`).classList.toggle("ligado", ligado);
  const nome = document.querySelector(`#aparelhos [data-nome="${aparelho}"]`);
  nome.classList.toggle("ligado", ligado);
  nome.title = ligado ? "ligado" : "desligado";
}

/** Enquanto alguém fala: abre as ondas ao lado da cabeça. */
export function ouvindo(sim) {
  document.body.classList.toggle("ouvindo", sim);
}

export function nivel(volume) {
  document.body.style.setProperty("--volume", volume.toFixed(3));
}

/** palpite: a palavra de maior chance. É diferente da classe quando a rede não passa do limiar de confiança. */
export function ouvi(classe, confianca, palpite) {
  const chance = `(${Math.round(confianca * 100)}%)`;
  $("ouvi").textContent = palpite === classe ? `Ouvi: ${NOMES[classe]} ${chance}` : `Fiquei na dúvida: “${NOMES[palpite]}”? ${chance}`;
}

/** Mostra o acerto medido no teste, que vem junto com a rede. */
export function acerto(fracao) {
  const porcento = (100 * fracao).toLocaleString("pt-BR", { maximumFractionDigits: 1 });
  $("acerto").textContent = `No teste, com gravações que a rede nunca tinha ouvido, eu acertei ${porcento}% dos comandos.`;
}

export function aviso(principal, apoio) {
  clearTimeout(relogio);
  barra(false);
  legenda(principal, apoio);
}
