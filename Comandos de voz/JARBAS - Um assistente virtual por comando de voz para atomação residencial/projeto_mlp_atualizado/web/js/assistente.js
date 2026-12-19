// Máquina de estados do JARBAS, a mesma do jarbas.py:
// repouso -> (ouviu "jarbas") -> acordado -> aparelho + ação, em qualquer ordem -> repouso.
//
// Diferença para o Python: aqui o prazo recomeça a cada palavra entendida, porque a página
// mostra uma barra com o tempo que resta, e ela volta a encher quando o JARBAS entende algo.
// Este arquivo não mexe na tela: ele recebe a classe e devolve o que aconteceu.

export const ACOES = ["ligue", "desligue"];
export const APARELHOS = ["tv", "cafe", "musica", "sala", "quarto", "cozinha", "ar-condicionado"];
export const PRAZO = 8;      // s

export class Assistente {
  constructor() {
    this.dormir();
  }

  dormir() {
    this.acordado = false;
    this.aparelho = null;
    this.acao = null;
    this.limite = Infinity;
  }

  /** Recebe a classe reconhecida e a hora em segundos. Devolve { tipo, ... }. */
  ouvir(classe, agora) {
    if (!this.acordado) {
      if (classe !== "jarbas") return { tipo: "dormindo", classe };
      this.acordado = true;
      this.limite = agora + PRAZO;
      return { tipo: "acordou" };
    }
    if (classe === "desconhecido") return { tipo: "nao-entendeu", ...this.pedido() };

    this.limite = agora + PRAZO;
    if (APARELHOS.includes(classe)) this.aparelho = classe;
    else if (ACOES.includes(classe)) this.acao = classe;

    if (this.aparelho && this.acao) {
      const { aparelho, acao } = this;
      this.dormir();
      return { tipo: "executou", aparelho, acao, mensagem: `${aparelho}_${acao}` };
    }
    return { tipo: "esperando", ...this.pedido() };
  }

  /** O que já foi dito e o que ainda falta. */
  pedido() {
    return { aparelho: this.aparelho, acao: this.acao };
  }

  /** Chamado de tempos em tempos: volta a dormir se ninguém falar dentro do prazo. */
  conferirPrazo(agora) {
    if (!this.acordado || agora < this.limite) return null;
    this.dormir();
    return { tipo: "esgotou" };
  }
}
