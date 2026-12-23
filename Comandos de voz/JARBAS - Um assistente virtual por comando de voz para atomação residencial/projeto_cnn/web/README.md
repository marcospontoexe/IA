# JARBAS no navegador, com a CNN

Esta pasta tem a página do JARBAS com a rede convolucional (CNN), para usar sem instalar nada: [marcospontoexe.github.io/IA/jarbas-cnn](https://marcospontoexe.github.io/IA/jarbas-cnn/). Um robô mordomo dorme até ouvir "Jarbas" e então liga e desliga os aparelhos de uma casa desenhada. A conversa é a mesma da [página da MLP](https://marcospontoexe.github.io/IA/jarbas/), a primeira versão; mudam a rede e o painel que mostra como ela chegou à resposta. Aqui você encontra como usar a página, como ela funciona, como ler o painel e o quanto o JARBAS acerta. No fim, há instruções para quem quiser mudar a página ou publicar a própria versão.

## Índice

- [Como usar](#como-usar)
- [Como funciona](#como-funciona)
- [O painel Como eu ouvi](#o-painel-como-eu-ouvi)
- [Receber os comandos no celular](#receber-os-comandos-no-celular)
- [O quanto ele acerta](#o-quanto-ele-acerta)
- [Limitações](#limitações)
- [Para quem for mexer no código](#para-quem-for-mexer-no-código)
- [Licenças](#licenças)

## Como usar

1. Abra a página e clique em **Ligar o microfone**. O navegador pede a sua permissão.
2. Diga "Jarbas". O robô tira a touca de dormir e abre os olhos.
3. Diga um aparelho ou cômodo: "TV", "café", "música", "sala", "quarto", "cozinha" ou "ar-condicionado".
4. Espere um instante e diga "ligue" ou "desligue". O item acende ou apaga na casa, e o robô volta a dormir. A ordem também pode ser a inversa: "ligue" e depois "TV".

A legenda embaixo do rosto mostra o que dá para dizer em cada momento, e a barra amarela, quanto tempo ele ainda espera (8 segundos, que recomeçam a cada palavra entendida). Se a rede der menos de 50% de chance à palavra mais provável, ele não executa nada e avisa que ficou na dúvida.

A voz é processada no próprio navegador. O áudio não é gravado nem enviado.

## Como funciona

```mermaid
flowchart LR
    M["Microfone"] --> E["escuta.js: blocos de 32 ms a 16 kHz"]
    E --> V["Silero VAD: alguém falou?"]
    V --> R["Recorte de 1,1 s"]
    R --> F["features.js: espectrograma log-Mel"]
    F --> N["jarbas.onnx: qual palavra?"]
    N --> A["assistente.js: estados"]
    A --> T["tela.js: rosto, legenda e casa"]
    A --> B["broker.js: MQTT (opcional)"]
```

Leia da esquerda para a direita: cada palavra percorre esse caminho em cerca de 1 segundo, o tempo de captar o recorte inteiro. É o mesmo caminho do `jarbas.py`, em Python.

| Arquivo | O que faz | Em relação à página da MLP |
| --- | --- | --- |
| `index.html`, `estilo.css` | a página, o rosto e a casa, desenhados em SVG | muda o painel "Como eu ouvi" |
| `js/principal.js` | liga as peças | quase igual |
| `js/escuta.js`, `js/microfone.worklet.js` | abrem o microfone, convertem para 16 kHz e separam cada palavra | iguais |
| `js/features.js` | calcula o espectrograma log-Mel, com as mesmas contas do `features.py` | log-Mel no lugar do MFCC |
| `js/rede.js` | roda as duas redes (a que detecta voz e a que reconhece a palavra) com o ONNX Runtime | entrada e saídas da CNN |
| `js/assistente.js` | a máquina de estados: dormindo, acordado, comando completo | igual |
| `js/tela.js`, `js/painel.js` | o que aparece na tela | aviso de dúvida e espectrograma |
| `js/desenho.js` | desenha a rede neural | novo |
| `js/broker.js` | envia os comandos por MQTT | igual |
| `modelo/` | as duas redes e os parâmetros delas, gravados pelo `exportar_web.py` | a CNN tem metade do tamanho |
| `fontes/` | a fonte das letras | igual |
| `testes/` | compara o navegador com o Python | outra referência |

O navegador baixa o ONNX Runtime e, se você usar o broker, a biblioteca MQTT.js do endereço cdn.jsdelivr.net. Na primeira visita são cerca de 5,4 MB: 3,2 MB do ONNX Runtime e 2,2 MB da página com as duas redes.

## O painel Como eu ouvi

O botão **Como eu ouvi** abre três figuras, refeitas a cada palavra:

1. **O som.** O volume captado, com o trecho de 1,1 s que foi para a rede em amarelo.
2. **O som em números.** O espectrograma log-Mel: o tempo na horizontal, 40 faixas de frequência na vertical. Vermelho é energia acima da média daquela faixa, e azul, abaixo. A tira embaixo acende nos instantes que mais pesaram na resposta.
3. **A resposta da rede.** Os três blocos de convolução, da entrada até a chance de cada palavra. Cada linha de um mapa é um filtro, e quanto mais amarelo, mais ele reagiu naquele instante. Apontar para um ponto contorna, no mapa anterior, o trecho que o gerou, até chegar à entrada. Apontar para um círculo da média mostra o peso dele até a palavra vencedora.

Os blocos têm 64, 96 e 128 filtros, e o desenho mostra 16 de cada: os que mais reagiram nos dois primeiros e, no último, os que mais pesaram na resposta.

A tira de instantes não é uma estimativa. Antes da saída, a CNN tira a média das 13 respostas de cada filtro no tempo, então a nota de uma palavra é a média de 13 parcelas, uma por instante, mais um valor fixo (o bias). A página mostra a parcela da palavra vencedora em comparação com a média das outras. Cada parcela vem de um trecho de 655 ms de som em volta do instante, por isso a tira aponta a região da pista, e não o ponto exato.

## Receber os comandos no celular

O botão **Enviar para um broker MQTT** publica cada comando como uma mensagem, por exemplo `tv_ligue`, a mesma do `jarbas.py`. O broker é um servidor que repassa mensagens para quem assina um tópico.

1. Instale o aplicativo MyMQTT no celular ([Android](https://play.google.com/store/apps/details?id=at.tripwire.mqtt.client) ou [iPhone](https://apps.apple.com/us/app/mymqtt/id1634425878)).
2. No aplicativo, conecte em `broker.hivemq.com`, porta `1883`, e assine o tópico que a página mostra. No mesmo navegador, o tópico é igual ao da página da MLP.
3. Na página, clique em **Conectar** e dê um comando.

O broker que já vem preenchido é público e serve para testes: quem souber o tópico vê as mensagens e pode enviar outras. A página também aceita outro broker, com usuário e senha. O endereço precisa começar com `wss://` (WebSocket criptografado), porque o navegador bloqueia conexões sem criptografia numa página publicada. Por isso, um Mosquitto com a configuração padrão na rede de casa não serve.

## O quanto ele acerta

Com gravações que as redes nunca tinham ouvido, passadas pelo caminho do microfone:

| Rede | Acerto nos 10 comandos |
| --- | --- |
| MLP | 82,3% |
| CNN (esta página) | 88,4% |

Fonte: `modelo/jarbas.json` de cada página, gravado pelo `exportar_web.py`. São as 189 gravações de comandos do conjunto de teste, passadas em blocos de 32 ms como se viessem do microfone; o valor é a média de 8 posições da palavra em relação aos blocos. Com o arquivo inteiro, e não ao vivo, a CNN acerta 88,9% (168 de 189), segundo a saída do `treino.py`.

O navegador responde igual ao Python nas 189 gravações, com diferença máxima de 0,0005 ponto percentual na confiança. Fonte: página `testes/`, no Chrome ([como abrir](#abrir-no-computador)). Os exemplos de outras palavras do teste são sintéticos e não entram nessa conta.

## Limitações

- Falando no microfone, a página funcionou bem no Chrome do Windows. No Edge, testei só com gravações no lugar do microfone. Ainda não medi o acerto com gente falando.
- Às vezes ele recusa um comando certo: no teste, 18 dos 189 comandos viraram "outra palavra", contra 13 na MLP. Em compensação, só 3 foram trocados por outro comando, contra 16.
- Depois de acordado, ele ainda pode confundir palavras que não são comandos com comandos.
- Quase todas as gravações do treino vieram do microfone de uma Orange Pi. Com outros microfones, o acerto pode ser diferente.
- Não testei no Firefox nem no Safari.
- A página precisa ficar aberta para ouvir.

## Para quem for mexer no código

Para usar o JARBAS, basta o [endereço da página](https://marcospontoexe.github.io/IA/jarbas-cnn/). Esta parte serve para testar mudanças antes de publicar e para publicar uma cópia do projeto.

### Abrir no computador

É preciso ter o projeto baixado, o Python instalado e internet. Abrir o `index.html` com dois cliques não funciona, porque o navegador bloqueia os módulos e a rede quando a página vem de um arquivo. Rode um servidor local nesta pasta:

```bash
python -m http.server 8000 --directory ../..
```

| Endereço | Para quê |
| --- | --- |
| `http://localhost:8000/projeto_cnn/web/` | usar o JARBAS |
| `http://localhost:8000/projeto_cnn/web/?simular` | testar a tela sem microfone, com um botão para cada palavra |
| `http://localhost:8000/projeto_cnn/web/testes/` | comparar o navegador com o Python |

Depois de uns 10 segundos, a página `testes/` deve mostrar "189 de 189 respostas iguais às do Python". Para parar o servidor, tecle Ctrl+C.

Depois de treinar a rede de novo, rode `python exportar_web.py` na pasta [projeto_cnn](../) (antes, uma vez, `pip install onnx onnxscript`). Ele atualiza as pastas `modelo/` e `testes/`.

### Publicar uma cópia

Cada envio para a branch `main` que mude algo nesta pasta publica a página sozinho, pelo arquivo `.github/workflows/publicar-jarbas.yml`, na raiz do repositório. O mesmo arquivo publica a página da MLP, porque cada publicação substitui o site inteiro. Ficam de fora os READMEs e as pastas `testes/`, que precisam dos áudios do projeto.

Numa cópia do repositório, libere uma vez: em **Settings > Pages > Source**, escolha **GitHub Actions**; depois, na aba **Actions**, abra "Publicar a página do JARBAS" e clique em **Run workflow**.

## Licenças

- Detector de voz [Silero VAD](https://github.com/snakers4/silero-vad): MIT (`modelo/LICENCA-silero-vad.txt`).
- Fonte [Baloo 2](https://github.com/EkType/Baloo2): SIL Open Font License (`fontes/LICENCA-baloo-2.txt`).
