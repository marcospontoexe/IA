# JARBAS com CNN: comandos de voz sem internet, com uma rede convolucional em PyTorch

Esta pasta tem a segunda etapa da atualização do JARBAS, o assistente de voz do meu TCC de 2018. Ele reconhece 10 comandos curtos ("Jarbas", "ligue", "desligue", "música", "sala", "quarto", "cozinha", "ar-condicionado", "TV" e "café") pelo microfone do computador, sem internet, no Windows e no Ubuntu. Aqui, a rede MLP da [primeira etapa](../projeto_mlp_atualizado/) dá lugar a uma rede convolucional (CNN), treinada e testada com as mesmas gravações. A explicação completa, com figuras, a comparação entre as duas e o motivo de cada escolha, está no notebook [jarbas_cnn.ipynb](jarbas_cnn.ipynb). Para usar sem instalar nada, abra a página [marcospontoexe.github.io/IA/jarbas-cnn](https://marcospontoexe.github.io/IA/jarbas-cnn/).

## Índice

- [O que mudou em relação à MLP](#o-que-mudou-em-relação-à-mlp)
- [Arquivos](#arquivos)
- [Como rodar](#como-rodar)
- [Resultados](#resultados)
- [Limitações](#limitações)

## O que mudou em relação à MLP

- **A entrada:** a rede recebe o espectrograma log-Mel (108 instantes × 40 faixas de frequência) como matriz, no lugar do MFCC achatado num vetor.
- **A rede:** três blocos de convolução que andam só no tempo, com 64, 96 e 128 filtros, e uma média no fim. São 190.923 pesos, contra 362.507 da MLP.
- **O treino:** apaga pedaços da entrada ao acaso (máscaras), usa dropout de 50% e o otimizador AdamW.

O resto é igual: as gravações, a separação por locutor, o aumento de dados, o detector de voz, o recorte de 1,1 s e a conversa do assistente.

```mermaid
flowchart LR
    A["Áudios de ../dataset/"] --> B["preparar_dados.py"]
    B --> C["treino.py"]
    C --> D["modelo/jarbas_cnn.pt"]
    D --> E["jarbas.py"]
    F["Microfone"] --> E
    E --> G["Comando reconhecido"]
    D --> H["exportar_web.py"]
    H --> I["Página web"]
```

Leia da esquerda para a direita: os áudios viram conjuntos de dados, o treino grava o modelo, e o assistente usa esse modelo para entender o que chega pelo microfone. A página web usa a mesma rede, convertida pelo `exportar_web.py`.

## Arquivos

| Arquivo | O que faz |
| --- | --- |
| `preparar_dados.py` | Lê `../dataset/`, separa por locutor, recorta a fala, cria os exemplos de "desconhecido", aumenta o treino e grava tudo em `dados/` |
| `treino.py` | Treina a rede com early stopping e grava `modelo/jarbas_cnn.pt`, o relatório e os gráficos |
| `jarbas.py` | O assistente: ouve o microfone, reconhece os comandos e executa a ação (opcionalmente por MQTT) |
| `exportar_web.py` | Leva a rede treinada para a página web |
| `web/` | A página que roda o JARBAS no navegador, com o [próprio README](web/README.md) |
| `features.py` | Transforma o recorte de áudio no espectrograma log-Mel que a rede recebe |
| `modelo.py` | Define a CNN e grava e lê o arquivo do modelo |
| `segmentador.py`, `aumento.py`, `audio_io.py` | Recorte da fala, cópias modificadas do treino e acesso ao áudio, como no projeto da MLP |
| `config.py` | Configurações comuns a todos os scripts |
| `experimentos/comparar.py` | Treina as outras configurações que testei; as medidas ficam em `experimentos/resultados.csv` |
| `experimentos/deslocamento.py` | Mede o acerto com a palavra fora do lugar em quatro redes; as medidas ficam em `experimentos/deslocamento.csv` |

As gravações novas são feitas com o `banco_dados.py` e o `gravar_ruido.py` do [projeto da MLP](../projeto_mlp_atualizado/), porque os dois projetos leem os mesmos áudios e os mesmos ruídos.

## Como rodar

**Pré-requisitos:** Python 3.10 ou mais novo, um microfone e os áudios em `../dataset/`. Testei com o Python 3.14 no Windows 10 e com o Python 3.12 no Ubuntu 24.04 (no WSL, que não tem microfone: lá usei só arquivos `.wav`). As bibliotecas são as mesmas do projeto da MLP: se você já criou o ambiente `venv-jarbas`, use o mesmo e pule o passo 1. O passo a passo detalhado da instalação está na seção 8 do [notebook da MLP](../projeto_mlp_atualizado/jarbas_atualizado.ipynb).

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

2. Confira a instalação com o modelo que já vem pronto. A resposta deve começar com `../dataset/10-Jarbas/2.wav: jarbas`.

   ```bash
   python jarbas.py --wav ../dataset/10-Jarbas/2.wav
   ```

3. Use o assistente. Diga "Jarbas", espere a resposta e diga o aparelho e a ação (por exemplo "TV" e depois "ligue"), com uma pequena pausa entre as palavras. Cada fala aparece como uma linha `ouvi: <classe> (confiança …)`.

   ```bash
   python jarbas.py --listar-dispositivos   # descubra o número do microfone, se precisar
   python jarbas.py                         # ou: python jarbas.py --dispositivo 3
   python jarbas.py --mqtt 192.168.0.10     # também publica "tv_ligue" no tópico "jarbas" (precisa do paho-mqtt)
   ```

4. Só se as gravações ou as configurações mudarem, gere os dados e treine de novo. O primeiro comando leva cerca de 40 segundos, e o segundo, cerca de 2 minutos. No fim aparece a linha `ACERTO NO TESTE (locutores nunca vistos): …`. Em outro sistema ou processador, o acerto pode mudar alguns pontos, mesmo sem alterar nada (veja [Limitações](#limitações)).

   ```bash
   python preparar_dados.py
   python treino.py
   ```

5. Se treinou de novo e quer usar a rede nova na página web, leve o modelo para ela.

   ```bash
   pip install onnx onnxscript   # só na primeira vez
   python exportar_web.py
   ```

O `preparar_dados.py`, o `treino.py`, o `jarbas.py` e o `experimentos/comparar.py` mostram as opções com `--help`.

## Resultados

As duas redes foram avaliadas no mesmo conjunto de teste, que só tem locutores que elas não ouviram no treino.

| Medida | MLP | CNN |
| --- | --- | --- |
| Teste completo (10 comandos e "desconhecido") | 79,3% | 85,6% |
| Teste com ruído de fundo a 10 dB | 78,8% | 82,2% |
| Só os 10 comandos | 84,7% | 88,9% |
| Só os 10 comandos, pelo caminho do microfone | 82,3% | 88,4% |

Fonte: `modelo/relatorio.json` de cada projeto, gravado pelo `treino.py` com a semente 2018, nas três primeiras linhas; seção 5.2 do [notebook](jarbas_cnn.ipynb) na última. O teste tem 208 exemplos: 189 de comandos e 19 de "desconhecido". No caminho do microfone, as 189 gravações passam em blocos de 32 ms, como ao vivo, e o valor é a média de 8 posições da palavra em relação aos blocos.

O resultado não veio de um sorteio favorável: treinando com cinco sementes, o acerto médio no teste completo foi de 86,8% ± 1,0%, contra 78,0% ± 0,9% da MLP (seção 5.4 do notebook).

Para saber se o ganho depende de quem caiu no teste, repeti o treino das duas redes em cinco divisões diferentes dos locutores. A CNN ganhou nas cinco: na média, 83,1% contra 75,3% no teste completo e 87,9% contra 81,5% nos comandos, sem usar o limiar de confiança (seção 5.3 do notebook).

## Limitações

- **"Jarbas"**, a palavra que acorda o assistente, não melhorou com a troca da rede: 7 acertos em 9 no teste. É o comando com menos gravações no banco (63, contra 127 a 136 dos outros).
- **"Desconhecido"** subiu de 5 para 10 acertos em 19, mas os exemplos do teste são todos sintéticos. Falta medir se a rede recusa palavras reais ditas por outras pessoas.
- **Comandos certos recusados:** 18 dos 189 comandos do teste viraram "desconhecido", contra 13 na MLP. Em troca, só 3 foram confundidos com outro comando, contra 16.
- **O limiar de confiança é instável.** Ele é escolhido em 201 exemplos de validação e foi de 30% a 50% entre as cinco sementes. No Ubuntu, o mesmo treino ficou com 55%, recusou mais comandos certos e acertou 82,7% do teste, contra 85,6% no Windows.
- **Microfone real:** as medidas usam gravações do banco, quase todas feitas com o microfone da Orange Pi. Ainda não medi o acerto da CNN com gente falando no microfone do computador.
