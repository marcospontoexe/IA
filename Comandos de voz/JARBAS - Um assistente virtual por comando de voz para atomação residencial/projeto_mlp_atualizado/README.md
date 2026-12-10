# JARBAS atualizado: comandos de voz sem internet, com MLP em PyTorch

Esta pasta tem a versão nova do JARBAS, o assistente de voz do meu TCC de 2018. Ele reconhece 10 comandos curtos ("Jarbas", "ligue", "desligue", "música", "sala", "quarto", "cozinha", "ar-condicionado", "TV" e "café") pelo microfone do computador, sem internet, no Windows e no Ubuntu. Aqui você encontra o que cada arquivo faz, como instalar e rodar, e os resultados medidos. A explicação completa, com a teoria e figuras, está no notebook [jarbas_atualizado.ipynb](jarbas_atualizado.ipynb).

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
| `segmentador.py` | Acha onde a fala começa (Silero VAD) e recorta 1,1 s a partir de 0,3 s antes dela |
| `features.py` | Transforma o recorte em 108 quadros × 13 coeficientes MFCC (1404 números) |
| `aumento.py` | Cria cópias modificadas dos áudios de treino (velocidade, deslocamento, reverberação, ruído, ganho) |
| `mfcc.py` | Lê `../dataset/`, separa por locutor, cria os exemplos de "desconhecido", aumenta o treino e grava os CSVs em `dados/` |
| `modelo.py` | Define a rede (MLP) e grava e lê o arquivo do modelo |
| `treino.py` | Treina a rede com early stopping e grava `modelo/jarbas_mlp.pt`, o relatório e os gráficos |
| `jarbas.py` | O assistente: ouve o microfone, reconhece os comandos e executa a ação (opcionalmente por MQTT) |
| `audio_io.py`, `config.py` | Leitura e gravação de áudio e as configurações comuns a todos os scripts |

## Como rodar

**Pré-requisitos:** Python 3.10 ou mais novo, um microfone e os áudios em `../dataset/`. Foi testado com o Python 3.14 no Windows; o Ubuntu não foi testado.

1. Crie um ambiente virtual e instale as dependências. No Ubuntu, instale antes a biblioteca de áudio do sistema e, se quiser um download bem menor, o PyTorch só para CPU.

   ```bash
   # Ubuntu
   sudo apt install libportaudio2
   python3 -m venv .venv
   source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

   ```powershell
   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1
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

Para gravar mais exemplos, use `python banco_dados.py --locutor v07`, trocando `v07` pelo código do voluntário, e depois rode os passos 2 e 3 de novo.

**Como verificar se deu certo:** `python jarbas.py --wav ../dataset/10-Jarbas/2.wav` deve responder `jarbas`. No modo com microfone, cada fala aparece como uma linha `ouvi: <classe> (confiança …)`.

## Resultados

O modelo gravado em `modelo/jarbas_mlp.pt` foi avaliado no conjunto de teste, que só tem locutores que a rede não viu no treino.

| Medida | Acerto |
| --- | --- |
| Teste completo (10 comandos e "desconhecido") | 78,8 % |
| Só os 10 comandos | 84,7 % |
| Teste com ruído de fundo a 10 dB | 77,4 % |

Fonte: saída do `python treino.py` (também gravada em `modelo/relatorio.json`), com os dados gerados pelo `python mfcc.py` e a semente 2018. O teste tem 208 exemplos: 189 de comandos e 19 de "desconhecido".

O TCC relata 93 % de acerto nos áudios de teste (seção 4.3 do PDF, figura 26) e acerto acima de 80 % nos testes com o assistente, em ambiente limpo e com ruído (capítulo 5). Esses números vêm de outros arquivos de teste e de atributos de 2018 que não podem ser recalculados a partir do banco atual, então não se comparam diretamente com a tabela acima.

Para ter uma comparação nos **mesmos** arquivos, o notebook aplica o método da adaptação em Python 3 do código do TCC (segmentação por energia, MFCC de 10 quadros de 110 ms e a rede de 36 neurônios do `rna_treino/treino.py`, reescrita em PyTorch) às mesmas 859 gravações de treino e 189 de teste, só com os 10 comandos. Esse resultado vale para a adaptação, e não para a rede do TCC, que o PDF descreve com outros valores de treino (180 épocas e taxa de aprendizado entre 0,005 e 0,008).

| Método | Acerto nos mesmos 189 arquivos de teste |
| --- | --- |
| Adaptação do TCC em Python 3 | 54,3 % (média de 3 sementes: 50,3 %, 55,0 % e 57,7 %) |
| Versão nova | 84,7 % |

Fonte: seção 6.3 do [notebook](jarbas_atualizado.ipynb). Nele também estão a variação com a semente (79,3 % ± 1,1 % no teste completo, em 5 treinos) e a matriz de confusão.

## Limitações

- Os exemplos da classe "desconhecido" são sintéticos (palavras invertidas, palavras emendadas e ruído), e a rede ainda erra muito nessa classe. Gravações reais com o `banco_dados.py` resolvem isso melhor.
- "Jarbas" tem só 60 gravações, contra 124 a 133 dos outros comandos.
- Todo o banco foi gravado com o microfone da Orange Pi; o microfone de um computador soa diferente.
- A MLP recebe o MFCC achatado num vetor e perde acerto quando a palavra começa mais cedo ou mais tarde no recorte. A próxima etapa é uma CNN pequena sobre o espectrograma log-Mel (veja a seção 7 do notebook).
