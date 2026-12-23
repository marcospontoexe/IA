"""Configurações compartilhadas por todos os scripts do JARBAS com CNN.

Qualquer valor que precise ser igual no treino e na execução fica aqui, num lugar só.
"""
from pathlib import Path

# --- Pastas -------------------------------------------------------------------
PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_MLP = PASTA_PROJETO.parent / "projeto_mlp_atualizado"   # o projeto anterior, com a MLP
PASTA_DATASET = PASTA_PROJETO.parent / "dataset"   # banco de áudios, o mesmo do projeto da MLP
PASTA_RUIDOS = PASTA_MLP / "ruidos"                 # ruído da casa, também o mesmo da MLP
PASTA_DADOS = PASTA_PROJETO / "dados"               # conjuntos gerados pelo preparar_dados.py
PASTA_MODELO = PASTA_PROJETO / "modelo"
ARQUIVO_MODELO = PASTA_MODELO / "jarbas_cnn.pt"

# --- Classes ------------------------------------------------------------------
# O índice de cada classe na saída da rede é a posição dela nesta lista.
CLASSES = ["jarbas", "ligue", "desligue", "musica", "sala", "quarto",
           "cozinha", "ar-condicionado", "tv", "cafe", "desconhecido"]
PASTAS_CLASSES = ["10-Jarbas", "11-Ligue", "12-Desligue", "13-Música", "14-Sala", "15-Quarto",
                  "16-Cozinha", "17-Ar-Condicionado", "18-TV", "19-Café", "20-Desconhecido"]
CLASSE_DESCONHECIDO = CLASSES.index("desconhecido")
ACOES = {"ligue", "desligue"}
APARELHOS = {"musica", "sala", "quarto", "cozinha", "ar-condicionado", "tv", "cafe"}

# --- Áudio ----------------------------------------------------------------------
FS = 16000               # Hz, taxa de amostragem de todo o projeto (mono, 16 bits)
DURACAO_GRAVACAO = 2.0   # s, duração de cada gravação do banco de dados
DURACAO_RECORTE = 1.1    # s, trecho entregue à rede: 0,3 s antes do início da fala e 0,8 s depois
PRE_GRAVACAO = 0.3       # s, áudio mantido antes do início da fala detectado pelo VAD

# --- Divisão do banco -------------------------------------------------------------
# Iguais aos da MLP: com a mesma semente, os dois projetos treinam e testam com os mesmos arquivos.
PROPORCAO_TREINO, PROPORCAO_VALIDACAO = 0.70, 0.15   # o resto (0,15) vai para o teste
ARQUIVOS_POR_LOCUTOR_TCC = 3   # no banco do TCC, cada voluntário gravou 3 vezes seguidas
SEMENTE = 2018

# --- Aumento de dados ---------------------------------------------------------------
PROPORCAO_RUIDOS = 0.5   # com arquivos em ruidos/, fração dos sorteios de ruído do treino que usa a pasta
