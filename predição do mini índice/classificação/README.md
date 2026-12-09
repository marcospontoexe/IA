# Previsão do mini-índice (WIN) com machine learning

Este projeto testa se dá para prever a direção do mini-índice brasileiro (WIN) entre 11:00 e
11:59 usando só o que aconteceu entre 09:00 e 10:59. Este README resume o
[notebook do projeto](classificação%20Compra-Lateral-Venda%20do%20WIN%20M5.ipynb): a pergunta,
o método, os resultados e as ideias necessárias para lê-los, com números e gráficos tirados da
execução gravada nele. A resposta curta é **não**: onze modelos, três testes estatísticos, uma
avaliação em dinheiro e um conjunto de teste guardado até o fim apontam para o mesmo lado. O
que o projeto entrega é o protocolo que permite afirmar isso sem se enganar.

## Índice

- [A pergunta](#a-pergunta)
- [O resultado, teste por teste](#o-resultado-teste-por-teste)
- [Como o experimento foi montado](#como-o-experimento-foi-montado)
  - [Dados](#dados)
  - [Features](#features)
  - [Rótulo](#rótulo)
  - [Protocolo de avaliação](#protocolo-de-avaliação)
- [Quatro ideias para ler os resultados](#quatro-ideias-para-ler-os-resultados)
- [Resultados](#resultados)
  - [Onze modelos contra o baseline](#onze-modelos-contra-o-baseline)
  - [Teste de permutação e comparação entre modelos](#teste-de-permutação-e-comparação-entre-modelos)
  - [Em dinheiro, depois do custo](#em-dinheiro-depois-do-custo)
  - [O holdout](#o-holdout)
- [O que não funcionou](#o-que-não-funcionou)
- [O que funcionou](#o-que-funcionou)
- [Limitações](#limitações)
- [Próximos passos](#próximos-passos)
- [Como reproduzir](#como-reproduzir)
- [Arquivos desta pasta](#arquivos-desta-pasta)

## A pergunta

O modelo olha as 24 velas de 5 minutos entre **09:00 e 10:59** (a *janela de entrada*) e
responde uma de três classes para a hora seguinte, **11:00 a 11:59** (a *janela-alvo*):

| Resposta | O que a estratégia faz |
|---|---|
| **Compra** | compra na abertura das 11:00 e sai no fechamento das 11:59 |
| **Venda** | vende na abertura das 11:00 e sai no fechamento das 11:59 |
| **Lateral** | fica de fora, sem pagar custo |

Os horários foram escolhidos porque cercam os dois momentos de maior energia do pregão: a
abertura, às 09:00, quando o mercado digere tudo o que aconteceu desde o fechamento anterior, e
a abertura americana, às 11:30, quando entra volume novo e o S&P 500 passa a puxar o Ibovespa.

## O resultado, teste por teste

Cada linha é uma pergunta diferente, respondida por um teste diferente:

| Pergunta | Como foi testada | Resultado |
|---|---|---|
| Algum modelo bate o chute trivial? | 11 modelos em validação cronológica de 5 folds | melhor tabular (XGBoost): **+0,07 p.p.**; melhor rede (CNN 1D): **+0,08 p.p.** |
| Esse ganho pode ser sorte? | teste de permutação, 200 embaralhamentos | **p = 0,284** |
| Algum modelo é melhor que os outros? | Friedman + Nemenyi nos 7 tabulares | **p = 0,616**; nenhum par difere; o baseline fica em 3º de 7 |
| Alguma feature separa as classes? | Kruskal-Wallis nas 22 features | 3 com p < 0,05 (o acaso daria ~1); **nenhuma** sobrevive à correção de Bonferroni |
| A estratégia dá dinheiro? | backtest fora da amostra, com custo de 7 pontos | **−9.700 pontos** (−R$ 1.940) |
| O resultado se sustenta em dado novo? | holdout de 244 dias, com regra de decisão escrita antes | ganho de **+0,4 p.p.**, contra um mínimo detectável de 8,4 p.p. |

Fonte: tabela "O resultado principal" da seção *Conclusão* do notebook, que aponta a célula de
origem de cada número. "p.p." é ponto percentual de acurácia: +0,07 p.p. é uma diferença de
0,0007 na acurácia.

## Como o experimento foi montado

```mermaid
flowchart TD
    A["Velas de 5 minutos do WIN<br/>1.248 pregões"] --> B["Features da manhã<br/>17 da janela + 5 de contexto"]
    A --> C["Rótulo da janela-alvo<br/>Compra / Lateral / Venda"]
    B --> D{"Separar o holdout<br/>últimos 244 dias"}
    C --> D
    D -->|conjunto de trabalho| E["Walk-forward em 5 folds<br/>11 modelos, baselines incluídos"]
    E --> F["Permutação e<br/>Friedman/Nemenyi"]
    F --> G["Backtest out-of-fold<br/>custo de 7 pontos"]
    G --> H["Holdout: medição final<br/>com regra de decisão escrita antes"]
    D -.->|guardado até o fim| H
    H --> I["Registro da rodada<br/>CSV e JSON"]
```

As setas cheias seguem a ordem de execução do notebook. A seta pontilhada é o holdout: ele é
separado logo depois que features e rótulos ficam prontos e só volta no fim, sem que nenhuma
escolha intermediária o use.

### Dados

| | |
|---|---|
| Ativo | `WIN$N`: mini-índice, série contínua, rolagem por liquidez, sem ajuste de preço |
| Fonte | exportação do MetaTrader 5 |
| Timeframe | M5 (velas de 5 minutos) |
| Período | 2021-08-12 a 2026-08-12 |
| Barras | 138.400 |
| Pregões | 1.248 |
| Dias com features e rótulo | 1.220, sendo 976 de trabalho e 244 de holdout |

Fonte: célula de validação da seção *Carregamento e validação dos dados* (período, barras e
pregões) e registro da rodada em `resultados_vol_0900-1100_config.json` (dias de trabalho e de
holdout).

O M5 foi escolhido por medição. Com os quatro timeframes exportados para o mesmo período, todos
rendem praticamente o mesmo número de dias, porque a amostra é o dia e não a vela. O que muda é
quantas velas cabem na janela de entrada: o M30 e o H1 têm só 4 e 2, poucas demais para as
features serem calculadas, e o M1 tem 120, o que deixaria as redes sequenciais com 600 valores
de entrada por dia para cerca de 1.200 dias.

### Features

Cada janela de entrada vira **17 números** sobre a própria manhã (direção, amplitude,
volatilidade, convicção, volume e momento: corpo, sombras, médias móveis, RSI, MACD) e mais
**5 de contexto** sobre o pregão anterior: gap de abertura, range de ontem, ATR de ontem,
posição no range de ontem e distância da média de 20 dias. Resumir em vez de jogar as 24 velas
cruas deixa 55 dias por feature na base completa (1.220 ÷ 22), contra 10 se cada vela virasse
5 colunas.

As redes neurais recebem as 24 velas em ordem, como um tensor de 24 × 5, junto com as 5 features
de contexto.

### Rótulo

O rótulo usa **só a janela-alvo** e compara o retorno da hora com um limiar que acompanha a
volatilidade recente (esquema `vol` do notebook):

```text
escala   = mediana dos |retornos| da janela-alvo nos 60 pregões anteriores

Compra   se  retorno > +0,161 × escala  e  pavio contra < 0,806 × escala
Venda    se  retorno < −0,161 × escala  e  pavio contra < 0,806 × escala
Lateral  nos demais casos
```

Os dois multiplicadores saem de calibrar o limiar em 50 pontos de retorno e 250 de pavio num dia
de volatilidade mediana (50 ÷ 310 = 0,161 e 250 ÷ 310 = 0,806, onde 310 pontos é a mediana da
escala). O "pavio contra" é o quanto o preço se afastou da abertura no sentido oposto ao do
fechamento: a distância até a mínima da hora num dia de alta, até a máxima num dia de baixa. Por
isso Lateral não quer dizer só "dia parado"; quer dizer também "dia que andou contra demais".
Nos 1.220 dias, a divisão ficou em 427 Venda, 401 Compra e 392 Lateral.

Fonte: bloco 3 da seção *Configuração* (fórmula e calibração) e
`resultados_vol_0900-1100_config.json` (distribuição das classes).

### Protocolo de avaliação

- **Holdout primeiro.** Os 244 dias finais (2025-08-18 a 2026-08-12) saem antes de qualquer
  treino ou comparação de modelos.
- **Walk-forward.** No conjunto de trabalho, 5 folds cronológicos: treina no passado e testa no
  trecho seguinte. Nada é embaralhado, e a padronização é ajustada só no treino de cada fold.
- **Sementes.** 10 por modelo tabular e 3 por rede neural; os números são média e desvio-padrão
  entre elas.
- **Baselines.** Um que chuta sempre a classe mais comum do treino e outro que sorteia na
  proporção das classes.
- **Custo.** 7 pontos por operação, ida e volta: 5 de spread (medido nas 138.400 barras, é 1
  tick do WIN) mais cerca de 1,4 de emolumentos, arredondado para cima. Cada ponto vale
  R$ 0,20.

## Quatro ideias para ler os resultados

**1. O que importa é o ganho sobre o baseline, não a acurácia.** Com três classes, o acaso já
acerta perto de 33%, e chutar sempre a classe mais comum acerta mais. No conjunto de trabalho,
Venda aparece em 348 dos 976 dias (35,7%); nos folds de teste, esse chute entrega 35,2% de
acurácia em média. Um modelo com 35% não aprendeu nada. Por isso as tabelas mostram
`ganho = acurácia do modelo − acurácia do baseline`, medidos nos mesmos dias.

**2. O melhor de várias tentativas é alto mesmo sem sinal.** Antes de fixar a janela, sete
combinações de horário foram testadas. A melhor deu +0,036 de ganho, mas, se as sete fossem puro
ruído, o maior valor esperado seria +0,029, e um máximo de +0,036 ou mais aparece em 30% das
simulações. Contra o piso teórico de 1/3, essa mesma janela fica em −0,004: o ganho dela vinha
de um baseline azarado, não de um modelo melhor. Escolher a janela pelo maior ganho seria
escolher o sorteio mais sortudo.

**3. O teste de permutação mede o acaso deste problema.** Os rótulos são embaralhados 200 vezes,
o que destrói qualquer relação entre features e resposta, e o walk-forward inteiro é refeito a
cada vez. O p-valor é a fração dessas rodadas que deu ganho igual ou maior que o real:
`p = (k + 1) / (N + 1) = (56 + 1) / (200 + 1) = 0,284`.

**4. O holdout só vale com a regra escrita antes.** A tabela que diz o que fazer com cada
resultado possível foi escrita antes da medição final. Sem ela, um número positivo vira
justificativa depois de visto.

Fonte: seções *O baseline em detalhe*, *Por que o maior de sete é grande mesmo sem sinal*,
*Teste de permutação* e *O holdout: o que é, para que serve, e o que eu fiz com o meu*; as
simulações estão nos Anexos A.1 e A.5.

## Resultados

### Onze modelos contra o baseline

A tabela mostra a acurácia média de cada modelo no walk-forward, o desvio-padrão entre
sementes e o ganho sobre o baseline majoritário medido nos mesmos folds.

| Modelo | Tipo | Sementes | Acurácia | ±dp | Ganho sobre o baseline |
|---|---|---:|---:|---:|---:|
| CNN 1D | rede | 3 | 0,3549 | 0,0031 | +0,0008 |
| XGBoost | tabular | 10 | 0,3526 | 0,0066 | +0,0007 |
| **Baseline (classe majoritária)** | tabular | 10 | **0,3519** | 0,0000 | 0 (é a referência) |
| LSTM | rede | 3 | 0,3491 | 0,0053 | −0,0050 |
| Gradient Boosting | tabular | 10 | 0,3488 | 0,0093 | −0,0031 |
| Random Forest | tabular | 10 | 0,3463 | 0,0075 | −0,0056 |
| MLP | rede | 3 | 0,3416 | 0,0037 | −0,0124 |
| Baseline (estratificado) | tabular | 10 | 0,3401 | 0,0131 | −0,0117 |
| TCN | rede | 3 | 0,3342 | 0,0083 | −0,0199 |
| SVM (RBF) | tabular | 10 | 0,3284 | 0,0000 | −0,0235 |
| Regressão logística | tabular | 10 | 0,3173 | 0,0000 | −0,0346 |

Fonte: `resultados_vol_0900-1100.csv`, gravado pela seção *Registro da rodada* a partir das
seções *Modelos tabulares* e *Modelos sequenciais (deep learning)*. Ganho = acurácia do modelo −
acurácia do baseline majoritário nos mesmos folds. As redes treinam numa amostra um pouco menor
(os dias que têm as 24 velas completas), e o baseline delas, medido nessa amostra, é 0,3540.

Só dois modelos ficam acima do baseline, e por menos de um décimo de ponto percentual. A
distância entre eles é menor que o desvio entre sementes de cada um.

![Acurácia dos modelos tabulares contra o baseline e o acaso](figuras/modelos-tabulares.png)

Fonte: figura gerada pela seção *Modelos tabulares* do notebook. A linha tracejada vermelha é o
baseline majoritário; a pontilhada cinza, o acaso com três classes (1/3).

### Teste de permutação e comparação entre modelos

O melhor modelo tabular, o XGBoost, foi submetido a 200 permutações dos rótulos. O teste refaz
o walk-forward com uma semente só, e nessa reconstrução o ganho real é −0,0012, e não os
+0,0007 da média de 10 sementes; os dois são indistinguíveis de zero. Esse ganho fica no meio
da distribuição do acaso: 56 dos 200 embaralhamentos deram ganho igual ou maior.

| Teste | Estatística | p |
|---|---|---:|
| Permutação, XGBoost | z = 0,60 | 0,284 |
| Friedman, 7 modelos tabulares × 5 folds | chi² = 4,452 | 0,616 |
| Nemenyi | distância crítica 4,03 contra amplitude observada de 2,30 entre os ranks | nenhum par difere |

Fonte: seção *Comparação estatística* do notebook.

![Distribuição nula do ganho por permutação, com o ganho observado](figuras/permutacao.png)

Fonte: figura gerada pela seção *Comparação estatística*. As barras são os ganhos com rótulos
embaralhados; a linha vermelha é o ganho real; a tracejada, o percentil 95 do acaso.

O baseline majoritário termina em **3º lugar entre os 7** no ranking de Friedman, à frente de
Random Forest, SVM e regressão logística: três dos cinco modelos de verdade.

### Em dinheiro, depois do custo

Cada dia do conjunto de trabalho foi previsto por um modelo que nunca o viu (previsão
*out-of-fold*), e a estratégia foi simulada com custo de 7 pontos por operação.

| | XGBoost | Aleatório (um sorteio) | Só comprar |
|---|---:|---:|---:|
| Operações | 545 | 554 | 810 |
| Pontos líquidos | −9.700 | +24.382 | −19.585 |
| Resultado em reais | −R$ 1.940 | +R$ 4.876 | −R$ 3.917 |
| Pontos por operação | −17,80 | +44,01 | −24,18 |

Fonte: seção *Avaliação econômica* do notebook. Resultado em reais = pontos líquidos × R$ 0,20.

![Curva de resultado acumulado do modelo, do sorteio e de só comprar](figuras/backtest-walk-forward.png)

Fonte: figura gerada pela seção *Avaliação econômica*.

O modelo perde dinheiro. A coluna do aleatório é **um único sorteio**: ela não mostra que o
acaso é melhor que o modelo, mostra que a variação entre sorteios é maior que a diferença entre
as estratégias.

### O holdout

O modelo levado ao holdout foi o XGBoost, treinado no conjunto de trabalho inteiro e avaliado
nos 244 dias guardados.

| | Holdout |
|---|---:|
| Acurácia do baseline | 0,3238 |
| Acurácia do modelo | 0,3279 |
| Ganho | +0,0041 (+0,4 p.p.) |
| Operações | 159 |
| Acerto nas operações | 51% |
| Resultado | +3.342 pontos (R$ 668,40) |

Fonte: seção *Holdout final* do notebook.

Um resultado positivo, com lucro e mais acertos que erros. Três testes, contra critérios
fixados antes da medição, mostram que ele não quer dizer nada:

1. **Poder estatístico.** Com 244 dias, o erro padrão da acurácia é de 3,0 p.p., e o ganho
   mínimo detectável com 95% de confiança e 80% de poder é de 8,4 p.p. O ganho de 0,4 p.p. fica
   a um vigésimo disso (z = 0,14, p bilateral = 0,891).
2. **Deriva da classe majoritária.** No conjunto de trabalho a classe mais comum era Venda; no
   holdout, Compra. O baseline, preso em Venda, perdeu 2,0 p.p. por isso, cinco vezes o ganho do
   modelo. Contra a classe majoritária real do holdout, o ganho vira **−1,6 p.p.**
3. **P&L contra o acaso.** Em 20.000 estratégias aleatórias com as mesmas 159 operações e o mesmo
   custo, o modelo cai no **percentil 70** (z = 0,51, p = 0,301).

![Resultado do modelo no holdout contra 20.000 estratégias aleatórias](figuras/holdout-contra-acaso.png)

Fonte: figura gerada pelo Anexo A.26 do notebook. As barras são o resultado de cada estratégia
aleatória; a linha azul, o resultado do modelo.

A regra escrita antes da medição dizia: ganho entre 0 e 8 p.p. é indistinguível de zero e deve
ser tratado como resultado nulo. Foi o que aconteceu.

![Matriz de confusão e curva de resultado no holdout](figuras/holdout.png)

Fonte: figura gerada pela seção *Holdout final*.

## O que não funcionou

| Tentativa | O que a medição mostrou |
|---|---|
| Trocar de timeframe (M1, M30, H1) | M30 e H1 não têm velas suficientes para as features; o M1 não dá ganho |
| Trocar a janela horária (7 combinações) | o melhor ganho (+0,036) é o que o acaso daria ao testar sete |
| Achatar as velas em colunas | 120 colunas para 1.213 dias, sem ganho na validação |
| Rótulo por clusterização (K-Means, DBSCAN) | sem estrutura de grupos; o rótulo muda conforme o período |
| Abstenção pela confiança do modelo | as probabilidades do modelo não indicam quando ele acerta |
| Selecionar features por informação mútua ou Kruskal | indistinguível de sortear o mesmo número de features |

Fonte: tabela "O que foi testado e não funcionou" da seção *Conclusão*, onde cada linha aponta a
seção com a medição.

## O que funcionou

- **Recuperar o histórico completo.** Trocar o M1 truncado pelo M5 de cinco anos levou a amostra
  de 121 para 1.240 dias úteis.
- **Resumir a janela em vez de achatá-la**, o que leva a razão de dias por feature de 10:1 para
  55:1.
- **O contexto do dia anterior.** Só as 5 features de contexto deram acurácia de 0,3640, contra
  0,3479 das 17 features da manhã e 0,3511 de todas as 22 (5 sementes cada, Anexo A.27). A
  diferença contra usar todas não passa da correção para seis comparações (p = 0,037 contra um
  limiar de 0,0083), então é uma pista, não um achado.
- **O protocolo.** Ele impediu que cinco resultados positivos falsos fossem tratados como
  descoberta, o último deles o próprio holdout.

Fonte: subseções *O que funcionou* e *Quais features usar, e por que não cortar nenhuma* da
seção *Conclusão*.

## Limitações

| Limitação | Consequência |
|---|---|
| 1.240 pregões é tudo o que a corretora tem desta série | não dá para aumentar a amostra |
| O holdout tem erro padrão de 3,0 p.p. | só detectaria ganhos acima de ~8 p.p. |
| Nenhum dado externo (S&P, VIX) | o que move o mercado às 11:30 não entra no modelo |
| Um único ativo, entre 2021 e 2026 | nada garante que o resultado valha para outro ativo ou período; o índice subiu 112% no período |
| As redes rodaram com 3 sementes, não 10 | os números das redes ainda não servem para publicação |

Fonte: tabela "Limitações que precisam constar no paper" da seção *Conclusão*.

## Próximos passos

O resultado nulo vale para esta pergunta: direção, nesta janela, com estas features. A lista de
variantes a testar foi fechada antes de rodar qualquer uma, e todas serão reportadas com
correção para múltiplas comparações (Holm-Bonferroni).

| Variante | O que muda | Hipótese |
|---|---|---|
| V1 | acrescenta o mini-dólar (WDO) | falta informação de fora do próprio ativo |
| V2 | acrescenta o futuro do S&P 500 | o que move a janela das 11h vem de fora do Brasil |
| V3 | move a janela-alvo para depois das 11:30 | o evento previsível é a abertura americana |
| V4 | prevê volatilidade em vez de direção | volatilidade tem memória; direção não tem |
| V5 | regressão do retorno em vez de três classes | discretizar em três classes joga informação fora |

Fonte: seção *O que vem depois*.

## Como reproduzir

O notebook roda de cima para baixo, sem pular células. Foi executado com Python 3.13.9 no
Windows (distribuição Anaconda) e estes pacotes:

```bash
pip install numpy==2.3.5 pandas==2.3.3 scikit-learn==1.7.2 scipy==1.16.3 matplotlib==3.10.6 seaborn==0.13.2 statsmodels==0.14.5 xgboost==3.4.0 tensorflow==2.21.0 keras-tcn==3.5.6
```

1. Abra o notebook no Jupyter, a partir desta pasta, para que ele encontre os arquivos CSV.
2. Execute todas as células em ordem (*Run All*). A rodada completa levou cerca de
   **43 minutos** neste computador; as partes mais demoradas são as redes neurais (9 minutos)
   e a varredura de hiperparâmetros do Anexo A.22 (13 minutos).
3. Confira o resultado: a célula de configuração imprime `Rótulo  : vol`, e a seção *Registro da
   rodada* regrava `resultados_vol_0900-1100.csv` com os mesmos números da tabela acima. As
   sementes são fixas, inclusive no TensorFlow, então a rodada se repete número a número.
4. Para atualizar as figuras deste README: `python figuras/extrair_figuras.py`.

Se for exportar os dados de novo pelo MetaTrader e o arquivo M5 vier com exatamente 100.000
linhas, a exportação foi cortada: em *Ferramentas → Opções → Gráficos*, coloque "Máx. barras no
gráfico" em ilimitado, reinicie, carregue o histórico do gráfico até o começo e exporte de novo.

## Arquivos desta pasta

```text
classificação/
├── classificação Compra-Lateral-Venda do WIN M5.ipynb   o estudo completo
├── README.md                                             este resumo
├── WIN$N_M5_BRUTO_COMPLETO.csv                           base lida pelo notebook (M5 convertido)
├── WIN$N_M5_202108120900_202608121830.csv                exportação bruta do M5
├── WIN$N_M1_…, WIN$N_M30_…, WIN$N_H1_….csv               exportações usadas na comparação de timeframes
├── coletar_m5.py                                         coleta do M5 pela API do MetaTrader 5
├── resultados_vol_0900-1100.csv e _config.json           tabela e configuração da rodada descrita aqui
├── resultados_fixo_… e resultados_tercis_…               rodadas exploratórias com os rótulos fixo e tercis
├── figuras/                                              figuras deste README e o script que as extrai
└── divulgacao/                                           rascunhos de post e imagem para o LinkedIn
```
