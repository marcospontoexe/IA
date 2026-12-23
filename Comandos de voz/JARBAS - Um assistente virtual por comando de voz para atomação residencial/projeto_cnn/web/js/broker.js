// Publica cada comando num broker MQTT, com a mesma mensagem do jarbas.py (por exemplo, tv_ligue).
// Uma página só consegue falar MQTT por WebSocket, e o navegador exige que ele seja criptografado (wss://).
const MQTT = "https://cdn.jsdelivr.net/npm/mqtt@5.18.0/dist/mqtt.esm.js";
const $ = (id) => document.getElementById(id);
let cliente = null, topico = "";

const lembrar = (chave, valor) => { try { localStorage.setItem(chave, valor); } catch { /* sem armazenamento */ } };
const lembrado = (chave) => { try { return localStorage.getItem(chave); } catch { return null; } };

function status(texto, tipo = "") {
  $("mqtt-status").textContent = texto;
  $("mqtt-status").dataset.tipo = tipo;
}

function mostrarConectado(sim) {
  $("mqtt-conectar").textContent = sim ? "Desconectar" : "Conectar";
  for (const id of ["mqtt-endereco", "mqtt-topico", "mqtt-usuario", "mqtt-senha"]) $(id).disabled = sim;
}

function desconectar(motivo = "Desconectado.", tipo = "") {
  cliente?.end(true);
  cliente = null;
  mostrarConectado(false);
  status(motivo, tipo);
}

async function conectar() {
  const endereco = $("mqtt-endereco").value.trim();
  topico = $("mqtt-topico").value.trim();
  if (!/^wss:\/\/|^ws:\/\/(localhost|127\.0\.0\.1)\b/.test(endereco)) {
    return status("O endereço precisa começar com wss://, porque o navegador só aceita conexões criptografadas.", "erro");
  }
  if (!topico || /[+#]/.test(topico)) return status("Escreva um tópico, sem os caracteres + e #.", "erro");
  lembrar("jarbas-endereco", endereco);
  lembrar("jarbas-topico", topico);
  mostrarConectado(true);
  status("Conectando…");
  try {
    const { default: mqtt } = await import(MQTT);
    cliente = mqtt.connect(endereco, {
      username: $("mqtt-usuario").value || undefined, password: $("mqtt-senha").value || undefined,
      connectTimeout: 10000, reconnectPeriod: 5000, clientId: "jarbas-" + Math.random().toString(16).slice(2, 10),
    });
  } catch (erro) {
    return desconectar(`Não consegui conectar: ${erro.message}`, "erro");
  }
  const este = cliente;
  let conectou = false;
  este.on("connect", () => { conectou = true; status("Conectado. O próximo comando será publicado.", "bom"); });
  este.on("error", (erro) => { if (este === cliente) desconectar(`O broker recusou a conexão: ${erro.message}`, "erro"); });
  este.on("close", () => {
    if (este !== cliente) return;
    if (conectou) status("A conexão caiu. Tentando de novo…", "erro");
    else desconectar("O broker não respondeu. Confira o endereço, a porta e a internet.", "erro");
  });
}

/** Publica o comando, se houver um broker conectado. */
export function publicar(mensagem) {
  if (!cliente) return;
  const hora = new Date().toLocaleTimeString("pt-BR");
  status(`Enviando “${mensagem}”…`);
  cliente.publish(topico, mensagem, { qos: 1 }, (erro) => {
    if (erro) status(`Não consegui enviar “${mensagem}”: ${erro.message}`, "erro");
    else status(`“${mensagem}” publicado em ${topico} às ${hora}.`, "bom");
  });
}

const copiaDoTopico = () => { $("mqtt-topico-copia").textContent = $("mqtt-topico").value.trim() || "(escreva um tópico acima)"; };

export function preparar() {
  $("mqtt-endereco").value = lembrado("jarbas-endereco") ?? $("mqtt-endereco").value;
  // um tópico só seu, porque o broker de teste é compartilhado com o mundo todo
  $("mqtt-topico").value = lembrado("jarbas-topico") ?? `jarbas/${Math.random().toString(36).slice(2, 8)}`;
  lembrar("jarbas-topico", $("mqtt-topico").value);
  copiaDoTopico();
  $("mqtt-topico").addEventListener("input", copiaDoTopico);
  $("mqtt-formulario").addEventListener("submit", (e) => {
    e.preventDefault();
    if (cliente) desconectar();
    else conectar();
  });
}
