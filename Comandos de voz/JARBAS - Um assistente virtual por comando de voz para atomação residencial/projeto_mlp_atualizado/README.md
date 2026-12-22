# JARBAS atualizado: comandos de voz sem internet, com MLP em PyTorch

Esta pasta tem a versão nova do JARBAS, o assistente de voz do meu TCC de 2018. Ele reconhece 10 comandos curtos ("Jarbas", "ligue", "desligue", "música", "sala", "quarto", "cozinha", "ar-condicionado", "TV" e "café") pelo microfone do computador, sem internet, no Windows e no Ubuntu. Aqui você encontra o que cada arquivo faz, como instalar e rodar, e os resultados medidos. A explicação completa, com a teoria e figuras, está no notebook [jarbas_atualizado.ipynb](jarbas_atualizado.ipynb).

Para experimentar sem instalar nada, abra a versão que roda no navegador: [marcospontoexe.github.io/IA/jarbas](https://marcospontoexe.github.io/IA/jarbas/). O código dela está em [web/](web/).

## Índice

- [O que mudou em relação ao TCC](#o-que-mudou-em-relação-ao-tcc)
- [Arquivos](#arquivos)
- [Como rodar](#como-rodar)
- [Resultados](#resultados)
- [Limitações](#limitações)

## O que mudou em relação ao TCC

O TCC rodava numa Orange Pi, em Python 2, com a biblioteca PyBrain. O código dele está nos anexos do PDF, e uma adaptação desse código para Python 3 está em [../projeto_tcc(back_up)/](../projeto_tcc%28back_up%29/). A versão nova:

- calcula os atributos num módulo único (`features.py`), usado no treino e na execução; no TCC havia cópias desse cálculo que divergiam;
- acha o começo da fala com o detector de voz Silero VAD e guarda 300 ms antes dele, no lugar do limiar de energia fixo;
- usa MFCC com quadros de 25 ms a cada 10 ms, em vez de 10 quadros de 110 ms;
- separa treino, validação e teste por locutor e só depois aumenta os dados do treino, agora com ruído de fundo e reverberação;
- escolhe os hiperparâmetros e o ponto de parada do treino pelo conjunto de validação (*early stopping*);
- tem a classe "desconhecido", para recusar o que não é comando;
- usa Python 3, PyTorch e sounddevice.

## Arquivos

Os scripts estão na ordem em que são usados.

| Arquivo | O que faz |
| --- | --- |
| `banco_dados.py` | Grava novos exemplos pelo microfone: 2 s, mono, 16 kHz, 16 bits, com um código para o voluntário no lugar do nome |
| `gravar_ruido.py` | Opcional: grava o ruído da casa (TV, ventilador, rua) em `ruidos/`, para o `mfcc.py` misturar às cópias do treino |
| `segmentador.py` | Acha onde a fala começa (Silero VAD) e recorta 1,1 s a partir de 0,3 s antes dela |
| `features.py` | Transforma o recorte em 108 quadros × 13 coeficientes MFCC (1404 números) |
| `aumento.py` | Cria cópias modificadas dos áudios de treino (velocidade, deslocamento, reverberação, ruído, ganho) |
| `mfcc.py` | Lê `../dataset/`, separa por locutor, cria os exemplos de "desconhecido", aumenta o treino e grava os CSVs em `dados/` |
| `modelo.py` | Define a rede (MLP) e grava e lê o arquivo do modelo |
| `treino.py` | Treina a rede com early stopping e grava `modelo/jarbas_mlp.pt`, o relatório e os gráficos |
| `jarbas.py` | O assistente: ouve o microfone, reconhece os comandos e executa a ação (opcionalmente por MQTT) |
| `exportar_web.py` | Opcional: leva a rede treinada para a página web, em `web/modelo/` |
| `audio_io.py`, `config.py` | Leitura e gravação de áudio e as configurações comuns a todos os scripts |

## Como rodar

**Pré-requisitos:** Python 3.10 ou mais novo, um microfone e os áudios em `../dataset/`. Foi testado com o Python 3.14 no Windows 10 e com o Python 3.12 no Ubuntu 24.04; no Ubuntu, a captura pelo microfone não foi testada. O passo a passo detalhado, desde o download do projeto até os problemas mais comuns, está na seção 8 do [notebook](jarbas_atualizado.ipynb).

1. Nesta pasta, crie um ambiente virtual, ative e instale as dependências. O ambiente fica na sua pasta de usuário porque, dentro do projeto, os caminhos do PyTorch passariam do limite de 260 caracteres do Windows.

   ```bash
   # Ubuntu
   sudo apt install python3-venv libportaudio2
   python3 -m venv ~/venv-jarbas
   source ~/venv-jarbas/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

   ```powershell
   # Windows (PowerShell)
   python -m venv "$HOME\venv-jarbas"
   & "$HOME\venv-jarbas\Scripts\Activate.ps1"
   pip install -r requirements.txt
   ```

2. Gere os conjuntos de dados (cerca de 1 minuto). No fim aparece uma tabela com a quantidade de exemplos por classe em cada conjunto.

   ```bash
   python mfcc.py
   ```

3. Treine a rede (menos de 1 minuto). No fim aparece a linha `ACERTO NO TESTE (locutores nunca vistos): …`. Com `--busca`, o script refaz a busca de hiperparâmetros, que leva cerca de 8 minutos.

   ```bash
   python treino.py
   ```

4. Use o assistente. Diga "Jarbas", espere a resposta e diga o aparelho e a ação (por exemplo "TV" e depois "ligue"), com uma pequena pausa entre as palavras.

   ```bash
   python jarbas.py --listar-dispositivos   # descubra o número do microfone, se precisar
   python jarbas.py                         # ou: python jarbas.py --dispositivo 3
   python jarbas.py --mqtt 192.168.0.10     # também publica "tv_ligue" no tópico "jarbas"
   ```

**Da segunda vez em diante:** o passo 1 não se repete. Abra um terminal, ative o ambiente, entre nesta pasta e rode `python jarbas.py`. Os passos 2 e 3 só são necessários de novo se as gravações ou as configurações mudarem; a seção 8.5 do notebook mostra cada caso.

Todos os scripts mostram as opções com `--help`, e a seção 5 do notebook explica cada uma. Para receber os comandos no celular por MQTT, veja a seção 5.8 dele.

Para gravar mais exemplos, use `python banco_dados.py --locutor v07`, trocando `v07` pelo código do voluntário, e depois rode os passos 2 e 3 de novo. Para a página web também usar a rede nova, rode `pip install onnx onnxscript` (só na primeira vez) e `python exportar_web.py`.

Para a rede se acostumar com o barulho da sua casa, use `python gravar_ruido.py --nome ventilador`, trocando `ventilador` pelo nome do ruído, e rode os passos 2 e 3 de novo. Sem outras opções, ele grava 30 s; `--segundos 60` muda a duração. Use o mesmo microfone do assistente e não deixe ninguém dizer os comandos durante a gravação. Com arquivos em `ruidos/`, metade dos ruídos sorteados para o treino vem deles; a validação e o teste não mudam. Os `.wav` dessa pasta vão para o GitHub com o projeto. O modelo publicado aqui foi treinado com quatro: chuva, conversa, liquidificador e trânsito.

**Como verificar se deu certo:** `python jarbas.py --wav ../dataset/10-Jarbas/2.wav` deve responder `jarbas`. No modo com microfone, cada fala aparece como uma linha `ouvi: <classe> (confiança …)`.

## Resultados

O modelo gravado em `modelo/jarbas_mlp.pt` foi avaliado no conjunto de teste, que só tem locutores que a rede não viu no treino.

| Medida | Acerto |
| --- | --- |
| Teste completo (10 comandos e "desconhecido") | 79,3 % |
| Só os 10 comandos | 84,7 % |
| Só os 10 comandos, pelo caminho do microfone | 82,3 % |
| Teste com ruído de fundo a 10 dB | 78,8 % |

Fonte: saída do `python treino.py` (também gravada em `modelo/relatorio.json`), com os dados gerados pelo `python mfcc.py` e a semente 2018. O teste tem 208 exemplos: 189 de comandos e 19 de "desconhecido". Os de "desconhecido" são sintéticos, porque as gravações reais dessa classe são todas minhas e ficaram no treino. O acerto pelo caminho do microfone vem do `python exportar_web.py`: as mesmas 189 gravações passam em blocos de 32 ms, como ao vivo, e o valor é a média de 8 posições da palavra em relação aos blocos. Ele é menor porque, ao vivo, o detector de voz decide sem ouvir o que vem depois.

O TCC relata 93 % de acerto nos áudios de teste (seção 4.3 do PDF, figura 26) e acerto acima de 80 % nos testes com o assistente, em ambiente limpo e com ruído (capítulo 5). Esses números vêm de outro conjunto de gravações: quase metade das que estão hoje no banco não estava no experimento de 2018 guardado no repositório, e elas são mais difíceis (seção 2 do notebook). Por isso, não se comparam diretamente com a tabela acima.

Para ter uma comparação nos **mesmos** arquivos, o notebook treina e testa a adaptação em Python 3 do código do TCC com as mesmas 889 gravações de treino e 189 de teste, só com os 10 comandos. Ela usa os parâmetros do PDF: segmentação por energia com limiar de 7 %, MFCC de 10 quadros de 110 ms e rede de 36 neurônios com taxa de aprendizado 0,005, momentum 0,06 e 180 épocas.

| Método | Acerto nos mesmos 189 arquivos de teste |
| --- | --- |
| Adaptação do TCC em Python 3, com os parâmetros do PDF | 63,0 % (média de 3 sementes: 63,0 %, 60,8 % e 65,1 %) |
| Versão nova | 84,7 % |

Fonte: seção 6.3 do [notebook](jarbas_atualizado.ipynb). Nele também estão a variação com a semente (78,0 % ± 0,9 % no teste completo, em 5 treinos) e a matriz de confusão.

## Limitações

- A classe "desconhecido" tem 67 gravações reais, todas minhas, completadas com exemplos sintéticos (palavras invertidas, palavras emendadas e ruído). Como são de uma pessoa só, elas ficam no treino, e o teste só tem exemplos sintéticos: a rede acerta 5 dos 19. Ainda falta medir se ela recusa palavras reais ditas por outras pessoas.
- A rede também recusa comandos certos: 13 dos 189 comandos do teste viraram "desconhecido".
- "Jarbas" tem só 63 gravações, contra 127 a 136 dos outros comandos.
- Quase todo o banco foi gravado com o microfone da Orange Pi; o microfone de um computador soa diferente.
- A MLP recebe o MFCC achatado num vetor e perde acerto quando a palavra começa mais cedo ou mais tarde no recorte. A próxima etapa é uma CNN pequena sobre o espectrograma log-Mel (veja a seção 7 do notebook).
