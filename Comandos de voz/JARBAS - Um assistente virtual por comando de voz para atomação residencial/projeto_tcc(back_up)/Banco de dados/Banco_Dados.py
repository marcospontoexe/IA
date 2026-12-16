'''
Grava os áudios do banco de dados, com os parâmetros do TCC (anexo A do PDF).
Precisa de Linux, por causa do arecord. Os arquivos são salvos na pasta atual.
'''
import os

speaker = input("Digite o nome do voluntário: ")
comandos = ["JARBAS", "LIGUE", "DESLIGUE", "MUSICA", "SALA",
            "QUARTO", "COZINHA", "AR-CONDICIONADO", "TV", "CAFE"]
repeticoes = 3

for i in range(0, len(comandos)):
    for rodada in range(0, repeticoes):  # grava os comandos três vezes
        print(f"\nDIGA {comandos[i]}...\n")
        os.system(
            f"arecord -D hw:audiocodec,0 -f dat -d 2 -c 1 -r 16000 {speaker}-{i}-{rodada}.wav")

'''
-D hw:audiocodec,0: dispositivo de entrada. "audiocodec" é a placa de som da Orange Pi Lite, que tem o microfone
                    embutido. Em outro computador, use o comando "arecord -l" para descobrir o card e o device.
-f dat: formato de 16 bits (o "dat" também define 48 kHz e 2 canais, mas as opções -c e -r trocam esses valores).
-d 2: duração da gravação, em segundos.
-c 1: número de canais. 1 é mono.
-r 16000: taxa de amostragem, em Hz.
{speaker}-{i}-{rodada}.wav: nome do arquivo, com o voluntário, o número do comando (0 a 9) e a repetição (0 a 2).
'''
