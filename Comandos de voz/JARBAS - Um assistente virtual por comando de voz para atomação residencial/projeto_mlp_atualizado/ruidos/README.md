# Ruídos da casa

Esta pasta guarda gravações do ruído do lugar onde o JARBAS vai ser usado, como TV, ventilador ou rua. O `mfcc.py` mistura pedaços delas às cópias do treino, para a rede aprender a reconhecer os comandos com esse barulho ao fundo. A pasta é opcional: sem nenhum `.wav` aqui, o `mfcc.py` usa só os trechos sem fala do banco e ruído gerado por computador.

Para gravar, rode na pasta do projeto:

```bash
python gravar_ruido.py --nome ventilador
```

Também dá para copiar `.wav` gravados de outro jeito, com pelo menos 0,5 s; o `mfcc.py` converte para mono e 16 kHz. Ninguém pode dizer os comandos do JARBAS durante a gravação.

Os `.wav` desta pasta vão para o GitHub junto com o projeto. Ouça cada gravação antes de publicar, porque ela pode ter pegado conversas.
