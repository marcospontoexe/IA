# JARBAS no navegador

Esta pasta tem a página do JARBAS, o assistente de voz do meu TCC, para usar sem instalar nada: [marcospontoexe.github.io/IA/jarbas](https://marcospontoexe.github.io/IA/jarbas/). Um robô mordomo dorme até ouvir "Jarbas" e então liga e desliga os aparelhos de uma casa desenhada. Aqui você encontra como usar a página, como ela funciona, como receber os comandos no celular e o quanto o JARBAS acerta. No fim, há instruções para quem quiser mudar a página ou publicar a própria versão.

## Índice

- [Como usar](#como-usar)
- [Como funciona](#como-funciona)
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

A legenda embaixo do rosto mostra o que dá para dizer em cada momento, e a barra amarela, quanto tempo ele ainda espera (8 segundos, que recomeçam a cada palavra entendida). O botão **Como eu ouvi** mostra o som captado, o MFCC e um desenho da rede neural, com a chance que ela deu a cada palavra. A cor de cada ligação é o peso sináptico dela, e apontar para um neurônio mostra os valores.

A voz é processada no próprio navegador. O áudio não é gravado nem enviado.

## Como funciona

```mermaid
flowchart LR
    M["Microfone"] --> E["escuta.js: blocos de 32 ms a 16 kHz"]
    E --> V["Silero VAD: alguém falou?"]
    V --> R["Recorte de 1,1 s"]
    R --> F["features.js: MFCC"]
    F --> N["jarbas.onnx: qual palavra?"]
    N --> A["assistente.js: estados"]
    A --> T["tela.js: rosto, legenda e casa"]
    A --> B["broker.js: MQTT (opcional)"]
```

Leia da esquerda para a direita: cada palavra percorre esse caminho em cerca de 1 segundo, o tempo de captar o recorte inteiro. É o mesmo caminho do `jarbas.py`, em Python.

| Arquivo | O que faz |
| --- | --- |
| `index.html`, `estilo.css` | a página, o rosto e a casa, desenhados em SVG |
| `js/principal.js` | liga as peças |
| `js/escuta.js`, `js/microfone.worklet.js` | abrem o microfone, convertem para 16 kHz e separam cada palavra |
| `js/features.js` | calcula o MFCC, com as mesmas contas do `features.py` |
| `js/rede.js` | roda as duas redes (a que detecta voz e a que reconhece a palavra) com o ONNX Runtime |
| `js/assistente.js` | a máquina de estados: dormindo, acordado, comando completo |
| `js/tela.js`, `js/painel.js` | o que aparece na tela |
| `js/desenho.js` | desenha a rede neural. São 362 mil ligações, então aparecem só as 14 entradas e os 16 neurônios ocultos que mais influenciaram a resposta |
| `js/broker.js` | envia os comandos por MQTT |
| `modelo/` | as duas redes e os parâmetros delas, gravados pelo `exportar_web.py` |
| `fontes/` | a fonte das letras |
| `testes/` | compara o navegador com o Python |

O navegador baixa o ONNX Runtime e, se você usar o broker, a biblioteca MQTT.js do endereço cdn.jsdelivr.net. Na primeira visita são cerca de 6 MB.

## Receber os comandos no celular

O botão **Enviar para um broker MQTT** publica cada comando como uma mensagem, por exemplo `tv_ligue`, a mesma do `jarbas.py`. O broker é um servidor que repassa mensagens para quem assina um tópico.

1. Instale o aplicativo MyMQTT no celular ([Android](https://play.google.com/store/apps/details?id=at.tripwire.mqtt.client) ou [iPhone](https://apps.apple.com/us/app/mymqtt/id1634425878)).
2. No aplicativo, conecte em `broker.hivemq.com`, porta `1883`, e assine o tópico que a página mostra.
3. Na página, clique em **Conectar** e dê um comando.

O broker que já vem preenchido é público e serve para testes: quem souber o tópico vê as mensagens e pode enviar outras. A página também aceita outro broker, com usuário e senha. O endereço precisa começar com `wss://` (WebSocket criptografado), porque o navegador bloqueia conexões sem criptografia numa página publicada. Por isso, um Mosquitto com a configuração padrão na rede de casa não serve.

## O quanto ele acerta

Com gravações que a rede nunca tinha ouvido, o JARBAS acerta **82,3 %** dos comandos pelo caminho do microfone.

Fonte: `modelo/jarbas.json`, gravado pelo `exportar_web.py`. São as 189 gravações de comandos do conjunto de teste, passadas em blocos de 32 ms como se viessem do microfone; o valor é a média de 8 posições da palavra em relação aos blocos. Com o arquivo inteiro, e não ao vivo, a mesma rede acerta 84,7 % (160 de 189), segundo a saída do `treino.py`.

O navegador responde igual ao Python nas 189 gravações reais do conjunto de teste, todas de comandos (os exemplos de outras palavras do teste são sintéticos), com diferença máxima de 0,0005 ponto percentual na confiança. Fonte: página `testes/`, no Chrome ([como abrir](#abrir-no-computador)).

Falando no microfone, a rede atual funcionou bem no Chrome do Windows. A versão anterior também funcionou no Chrome do celular e no Edge do computador, onde ainda não repeti o teste. Esses testes foram só de uso, sem medir o acerto.

## Limitações

- Depois de acordado, ele ainda confunde palavras que não são comandos com comandos.
- Às vezes ele recusa um comando certo: no teste, 13 dos 189 comandos viraram "outra palavra".
- Quase todas as gravações do treino vieram do microfone de uma Orange Pi. Com outros microfones, o acerto pode ser diferente.
- Não testei no Firefox nem no Safari.
- A página precisa ficar aberta para ouvir.

## Para quem for mexer no código

Para usar o JARBAS, basta o [endereço da página](https://marcospontoexe.github.io/IA/jarbas/). Esta parte serve para testar mudanças antes de publicar e para publicar uma cópia do projeto.

### Abrir no computador

É preciso ter o projeto baixado, o Python instalado e internet. Abrir o `index.html` com dois cliques não funciona, porque o navegador bloqueia os módulos e a rede quando a página vem de um arquivo. Rode um servidor local nesta pasta:

```bash
python -m http.server 8000 --directory ../..
```

| Endereço | Para quê |
| --- | --- |
| `http://localhost:8000/projeto_mlp_atualizado/web/` | usar o JARBAS |
| `http://localhost:8000/projeto_mlp_atualizado/web/?simular` | testar a tela sem microfone, com um botão para cada palavra |
| `http://localhost:8000/projeto_mlp_atualizado/web/testes/` | comparar o navegador com o Python |

Depois de uns 10 segundos, a página `testes/` deve mostrar "189 de 189 respostas iguais às do Python". Para parar o servidor, tecle Ctrl+C.

Depois de treinar a rede de novo, rode `python exportar_web.py` na pasta [projeto_mlp_atualizado](../) (antes, uma vez, `pip install onnx onnxscript`). Ele atualiza as pastas `modelo/` e `testes/`.

### Publicar uma cópia

Cada envio para a branch `main` que mude algo nesta pasta publica a página sozinho, pelo arquivo `.github/workflows/publicar-jarbas.yml`, na raiz do repositório. Ficam de fora este README e a pasta `testes/`, que precisa dos áudios do projeto.

Numa cópia do repositório, libere uma vez: em **Settings > Pages > Source**, escolha **GitHub Actions**; depois, na aba **Actions**, abra "Publicar a página do JARBAS" e clique em **Run workflow**.

## Licenças

- Detector de voz [Silero VAD](https://github.com/snakers4/silero-vad): MIT (`modelo/LICENCA-silero-vad.txt`).
- Fonte [Baloo 2](https://github.com/EkType/Baloo2): SIL Open Font License (`fontes/LICENCA-baloo-2.txt`).
