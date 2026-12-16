'''
Ajustes para o PyBrain 0.3.3 funcionar num SciPy atual. Importe este módulo antes do pybrain.

O PyBrain 0.3.3 foi escrito para o SciPy anterior à versão 1.0, que repetia as funções do numpy
(scipy.random, scipy.zeros...) e tinha a função scipy.linalg.expm2. Esses nomes foram removidos do SciPy.
Aqui eles voltam a apontar para as funções atuais equivalentes; a lógica do PyBrain não muda.

Testado com Python 3.10, numpy 1.23.5, scipy 1.9.3 e pandas 1.5.3. Com o numpy 2 não funciona.
'''
import warnings

import numpy
import scipy
import scipy.linalg

warnings.filterwarnings("ignore", category=DeprecationWarning)

for nome in dir(numpy):
    if not nome.startswith("_") and not hasattr(scipy, nome):
        setattr(scipy, nome, getattr(numpy, nome))
if not hasattr(scipy.linalg, "expm2"):
    scipy.linalg.expm2 = scipy.linalg.expm
