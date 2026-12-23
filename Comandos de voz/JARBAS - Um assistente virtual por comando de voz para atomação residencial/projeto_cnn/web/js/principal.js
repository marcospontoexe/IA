// Liga as peças da página: microfone -> escuta -> rede -> assistente -> tela, painel e broker.
import { Assistente } from "./assistente.js";
import { abrirMicrofone, Escuta } from "./escuta.js";
import { carregar } from "./rede.js";
import * as broker from "./broker.js";
import * as painel from "./painel.js";
import * as tela from "./tela.js";

const $ = (id) => document.getElementById(id);
const assistente = new Assistente();
const agora = () => performance.now() / 1000;
let motor = null, escuta = null, desligarMicrofone = null;

/** Uma palavra reconhecida: atualiza o assistente, a tela e, se for um comando completo, o broker. */
function palavra(classe, confianca, palpite = classe) {
  const evento = assistente.ouvir(classe, agora());
  tela.ouvi(classe, confianca, palpite);
  tela.mostrar(evento);
  if (evento.tipo === "executou") broker.publicar(evento.mensagem);
}

setInterval(() => {
  if (escuta?.capturando) return;                // alguém está falando: espera a palavra terminar
  const evento = assistente.conferirPrazo(agora());
  if (evento) tela.mostrar(evento);
}, 200);

async function ligar() {
  const botao = $("comecar");
  botao.disabled = true;
  botao.textContent = "Preparando…";
  tela.aviso("Só um instante.", "Estou carregando a rede neural. Na primeira vez são pouco mais de 5 MB.");
  try {
    motor ??= await carregar();
  } catch (erro) {
    console.error(erro);
    return falhou("Não consegui carregar a rede neural.", "Confira a internet e tente de novo.");
  }
  tela.acerto(motor.info.acerto_ao_vivo);
  const { fs, passo } = motor.info.config_features;
  escuta = new Escuta(motor.vad(), motor.info, {
    aoComecar: () => tela.ouvindo(true),
    aoDesistir: () => tela.ouvindo(false),
    aoOuvir: async (captura) => {
      const resposta = await motor.classificar(captura.recorte);
      tela.ouvindo(false);
      painel.guardar({ ...captura, ...resposta, fs, passo, classes: motor.info.classes, limiar: motor.info.limiar, nucleo: motor.info.nucleo });
      palavra(resposta.classe, resposta.confianca, resposta.palpite);
    },
  });
  tela.aviso("Posso usar o microfone?", "O navegador vai pedir a sua permissão.");
  try {
    desligarMicrofone = await abrirMicrofone((bloco) => {
      tela.nivel(Math.min(1, 10 * Math.sqrt(bloco.reduce((s, x) => s + x * x, 0) / bloco.length)));
      return escuta.alimentar(bloco);
    });
  } catch (erro) {
    console.error(erro);
    if (erro.name === "NotAllowedError") {
      return falhou("Sem o microfone eu não ouço você.", "Libere o microfone no cadeado ao lado do endereço da página e tente de novo.");
    }
    if (erro.name === "NotFoundError") return falhou("Não achei um microfone.", "Conecte um ao computador e tente de novo.");
    return falhou("Não consegui abrir o microfone.", "Veja se outro programa está usando e tente de novo.");
  }
  botao.disabled = false;
  botao.textContent = "Desligar o microfone";
  botao.classList.replace("principal", "secundario");
  tela.repouso();
}

function falhou(principal, apoio) {
  desligar();
  tela.aviso(principal, apoio);
}

function desligar() {
  desligarMicrofone?.();
  desligarMicrofone = escuta = null;
  assistente.dormir();
  tela.ouvindo(false);
  tela.desligado();
  const botao = $("comecar");
  botao.disabled = false;
  botao.textContent = "Ligar o microfone";
  botao.className = "principal";
}

$("comecar").addEventListener("click", () => (desligarMicrofone ? desligar() : ligar()));

// botões que abrem e fecham os painéis
for (const botao of document.querySelectorAll("[aria-controls]")) {
  const alvo = $(botao.getAttribute("aria-controls"));
  botao.addEventListener("click", () => {
    alvo.hidden = !alvo.hidden;
    botao.setAttribute("aria-expanded", String(!alvo.hidden));
    if (alvo.hidden) return;
    painel.desenhar();
    alvo.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  });
}
broker.preparar();

// Modo de teste, sem microfone: index.html?simular mostra um botão para cada palavra.
if (new URLSearchParams(location.search).has("simular")) {
  const barra = document.createElement("div");
  barra.className = "simulador";
  for (const [classe, nome] of Object.entries(tela.NOMES)) {
    const botao = document.createElement("button");
    botao.type = "button";
    botao.textContent = nome;
    botao.onclick = () => palavra(classe, 1);
    barra.append(botao);
  }
  document.body.append(barra);
  $("comecar").hidden = true;
  tela.repouso();
}
