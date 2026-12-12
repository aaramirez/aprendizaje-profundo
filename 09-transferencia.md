---
titulo: "Transferencia de aprendizaje y ajuste de modelos preentrenados"
curso: "Aprendizaje profundo"
posicion: "Capítulo 09 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/09-transferencia.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Transferencia de aprendizaje y ajuste de modelos preentrenados

*Casi nadie entrena una red desde cero: se parte de una que ya aprendió con millones de imágenes y se la adapta con pocos datos propios. Este capítulo muestra por qué funciona, cuándo congelar y cuándo ajustar, cuántos datos hacen falta y dónde se consiguen modelos con una licencia que permita usarlos.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/09-transferencia.html.

## Por qué las primeras capas sirven para casi todo

El equipo de Rosa Duarte cumplió con lo pedido: etiquetó 200 casillas de formularios reales, 20 de cada dígito, más 500 para medir. Paula Medina pasó por ellas la red de referencia, la que acierta el 96,4 % de los dígitos de MNIST (la base de LeCun, Cortes y Burges, de 1998). En las casillas de la oficina acertó el 51,2 %. «¿Tan mala es?», preguntó Simón Arce. «No es mala, es de otro lado», respondió Paula. Las casillas tienen trazo de bolígrafo más grueso, vienen algo inclinadas, a veces conservan un resto del borde impreso y traen el ruido del escáner. La red aprendió con dígitos limpios y centrados.

Bruno Salgado hizo la cuenta: si para MNIST hicieron falta 60.000 dígitos etiquetados, ¿hay que etiquetar 60.000 casillas? La respuesta corta es no. La red ya sabe mucho de trazos, curvas y cruces; lo que le falta es acostumbrarse al estilo nuevo. Aprovechar lo que una red aprendió en una tarea para resolver otra se llama **transferencia de aprendizaje** (*transfer learning*).

> **Imagínalo así.** Alguien que maneja un auto hace años aprende a manejar una camioneta en una tarde: ya sabe mirar los espejos, anticipar una curva y frenar a tiempo. Lo nuevo es el tamaño, los puntos ciegos y la caja de cambios. No vuelve a la escuela de manejo a empezar por las señales de tránsito. Una red preentrenada es ese conductor con experiencia.

En los laboratorios de este capítulo, las casillas «de la oficina» son simuladas: dígitos de MNIST a los que se les agregó trazo grueso, inclinación, un resto del borde de la casilla y ruido. Las verdaderas tienen datos personales y no pueden salir de la oficina; el efecto que se mide es el mismo.

¿Por qué sirve lo aprendido en otra tarea? Por la **jerarquía de características** (*feature hierarchy*) del capítulo 06. En una red convolucional, la primera capa aprende detectores de bordes y manchas de color; las siguientes, texturas y patrones; las del final, partes de objetos y objetos enteros. Los bordes y las texturas aparecen en cualquier imagen, sea un perro, un tornillo o un 7. Las capas finales, en cambio, se especializan en las clases que la red vio al entrenar. En 2014, Jason Yosinski y sus colegas lo midieron: copiaron capas de una red entrenada con unas clases de ImageNet a otra que debía aprender clases distintas, y encontraron que las primeras capas se podían transferir casi sin pérdida, mientras que las últimas servían menos cuanto más distintas eran las dos tareas.

La red preentrenada que más se usa como punto de partida en visión está entrenada con **ImageNet** (la competencia ILSVRC): unos 1,2 millones de fotos de 1.000 clases, desde razas de perros hasta hongos y tazas. Con tanta variedad, sus primeras capas aprendieron a ver casi cualquier cosa.

*Diagrama: **De general a específico, y qué se congela.** Arriba, ResNet-18 tal como se entrenó con ImageNet: cinco bloques convolucionales que, de izquierda a derecha, detectan bordes, texturas, patrones, partes y objetos, y una salida de 1.000 clases. Abajo, la misma red para las casillas: los primeros bloques quedan congelados (con candado), los últimos se pueden ajustar (borde punteado) y la salida de 1.000 clases se cambia por una nueva de 10 dígitos, que siempre se entrena.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/09-transferencia.html#09-diagrama-1))

## Extraer características: congelar la red y entrenar solo la cabeza

La forma más simple de transferir es usar la red preentrenada como una máquina de describir imágenes. Se le quita la última capa, la que decide entre las 1.000 clases de ImageNet, y se la reemplaza por una nueva, la **cabeza** (*head*), con una salida por cada clase de la tarea propia. El resto de la red, el **cuerpo** o **columna** (*backbone*), se **congela** (*freeze*): sus pesos no cambian. Solo se entrena la cabeza.

> **Imagínalo así.** Contratas a un traductor experto para que lea cartas en japonés y te diga de qué hablan. Él no aprende nada nuevo: traduce. Tú, con sus traducciones, aprendes a ordenar las cartas en tus carpetas. El cuerpo congelado es el traductor; la cabeza eres tú, aprendiendo a decidir con lo que él te dice.

A esto se le llama **extraer características** (*feature extraction*). Para cada imagen, el cuerpo calcula un vector de números, sus **características** (*features*): 512 en ResNet-18, 64 en la red de referencia del curso. Como el cuerpo no cambia, ese vector se calcula una sola vez por imagen y se guarda. Entrenar la cabeza es después tan barato como una regresión logística sobre esos números, el modelo del curso de [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html). Tiene tres ventajas: es rapidísimo, cabe en cualquier computadora y, con pocos pesos que aprender, es difícil sobreajustar.

En el navegador no cabe ResNet-18, así que el laboratorio arma la misma situación en chico. La red preentrenada es la red de referencia del curso (196 → 64 → 10), entrenada con los 60.000 dígitos de MNIST. La tarea nueva son las casillas simuladas de la oficina. Se comparan dos caminos con las mismas pocas casillas etiquetadas: entrenar la misma red desde cero, con pesos al azar, o partir de los pesos preentrenados y ajustarlos.

> **Laboratorio interactivo: Con 50 imágenes: entrenar desde cero frente a ajustar un modelo preentrenado, con la precisión de cada uno**
>
> La red de referencia, tal cual, y dos redes que aprenden con las mismas casillas etiquetadas. Deja 5 casillas por dígito (50 en total) y pulsa «Entrenar las dos redes»: mira cómo sube cada curva y lee qué casillas acierta cada una. Después baja a 1 por dígito y súbelo a 20. Por último, pulsa «Repetir con 1, 2, 5, 10 y 20 por dígito» para ver toda la curva de una vez.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/09-transferencia.html#09-lab-1

Con 50 casillas, la red entrenada desde cero llega al 56,0 % y la preentrenada ajustada al 78,4 %, 22 puntos más. La diferencia no está en la forma de la red, que es la misma, sino en el punto de partida: la desde cero tiene que descubrir qué es un trazo con 50 ejemplos; la otra ya lo sabe y solo tiene que adaptarse.

## Ajuste fino: descongelar capas con una tasa de aprendizaje baja

Congelar todo el cuerpo es seguro, pero deja la red ciega a lo que es propio de los datos nuevos: si las casillas tienen un tipo de ruido que ImageNet nunca mostró, los detectores congelados no se adaptan. El **ajuste fino** (*fine-tuning*) descongela algunas capas del cuerpo, o todas, y las sigue entrenando con los datos propios.

> **Imagínalo así.** Un sastre no corta un traje nuevo para cada cliente: toma uno de su talla más parecida y lo ajusta. Entra un poco la cintura, sube el ruedo. Si en lugar de ajustar tomara las tijeras y cortara como si la tela fuera nueva, arruinaría un traje bien hecho. El ajuste fino es la aguja; una tasa de aprendizaje alta, las tijeras.

El cuidado principal es la **tasa de aprendizaje**. Los pesos preentrenados están en un buen lugar del paisaje de pérdida del capítulo 02. Con una tasa alta, los primeros pasos, guiados por unos pocos ejemplos, los sacan de ahí y la red pierde lo que sabía: es el **olvido catastrófico** (*catastrophic forgetting*). Por eso el ajuste fino usa tasas bajas, típicamente diez veces menores que las de entrenar desde cero. Hay tres variantes muy usadas:

- **Tasas por capa** (*discriminative learning rates*): la cabeza nueva aprende con una tasa normal, las últimas capas del cuerpo con una menor y las primeras con una menor todavía, o nada.
- **Descongelar de a poco** (*gradual unfreezing*): primero se entrena solo la cabeza; cuando se estabiliza, se descongela el último bloque, después el anterior. Así la cabeza nueva, que empieza al azar, no manda gradientes caóticos a un cuerpo que estaba bien. Estas dos ideas las popularizó el método ULMFiT, de Jeremy Howard y Sebastian Ruder (2018).
- **Normalización fija**: con pocos datos, las capas de normalización por lotes del capítulo 05 se dejan en modo de evaluación, con las medias y varianzas que aprendieron con ImageNet, porque un minilote de 25 casillas no alcanza para estimarlas bien.

> **Laboratorio interactivo: Elige cuántas capas descongelar y mira el resultado y el tiempo de entrenamiento**
>
> La red de referencia y las casillas simuladas, con cuatro opciones: no entrenar nada, entrenar solo la capa de salida, entrenar toda la red o entrenarla desde cero. Corre las cuatro con la tasa 0,001 y compara exactitud y tiempo en la tabla. Después elige «Toda la red» y sube la tasa a 0,03: mira los mapas de pesos y la exactitud. Por último, activa «Capa de salida nueva, con pesos al azar» y repite «Solo la capa de salida».
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/09-transferencia.html#09-lab-2

Con la tasa 0,001, entrenar solo la capa de salida llega al 79,2 % en una décima de segundo; ajustar toda la red llega al 78,8 % y tarda unas seis veces más, porque cada paso recorre las dos capas hacia adelante y hacia atrás, mientras que la capa congelada se calcula una sola vez. Con la tasa 0,03, el ajuste completo cae al 65,6 % y los pesos de la capa oculta se mueven un 68 %: los mapas de la figura del laboratorio dejan de parecerse a los originales. Es el olvido catastrófico a la vista. Y con una salida nueva al azar, la cabeza sola baja al 53,2 %: tiene que aprender desde cero qué neurona oculta corresponde a cada dígito, con 50 ejemplos.

Ese último resultado tiene una lectura práctica. En el laboratorio, las clases son las mismas (diez dígitos) y la salida vieja es un buen punto de partida. Cuando las clases son otras, como pasar de las 1.000 clases de ImageNet a los 10 dígitos, la cabeza siempre es nueva, y entonces conviene entrenarla primero sola, o con una tasa mayor que el cuerpo, antes de ajustar lo demás.

> **Un caso real.** En 2017, un equipo de la Universidad de Stanford publicó en *Nature* un clasificador de lesiones de piel que igualaba a 21 dermatólogos certificados al distinguir, en fotos, los cánceres de piel más frecuentes de las lesiones benignas. No entrenaron una red desde cero: partieron de Inception v3, una red convolucional preentrenada con ImageNet, y la ajustaron con unas 129.000 imágenes clínicas de más de 2.000 enfermedades. ImageNet no tiene ni una foto de un lunar; aun así, lo que la red aprendió de bordes, texturas y colores sirvió como base para aprender a mirar piel.

## Cuántos datos hacen falta

No hay un número mágico, pero sí una regla de forma: cuanto menos datos propios, más gana el preentrenado. El botón de curva del primer laboratorio lo muestra con las casillas simuladas:

| Casillas etiquetadas | Desde cero | Preentrenada y ajustada |
|---|---|---|
| 10 (1 por dígito) | 34,8 % | 68,6 % |
| 20 | 46,8 % | 72,2 % |
| 50 | 56,0 % | 78,4 % |
| 100 | 66,8 % | 82,0 % |
| 200 | 76,2 % | 83,0 % |

Con una sola casilla por dígito, la preentrenada ya duplica a la otra. Con 200, la diferencia se achica a 7 puntos y sigue cerrándose: con suficientes datos propios, una red desde cero termina alcanzando a la preentrenada, aunque tarde más en llegar. La otra variable es el parecido entre los datos propios y los del preentrenado. Dígitos con otro estilo se parecen mucho a MNIST; radiografías o imágenes de satélite se parecen poco a las fotos de ImageNet.

*Diagrama: **¿Congelar, ajustar o empezar de cero?** El eje horizontal es cuántos datos propios etiquetados hay; el vertical, cuánto se parecen a los datos con que se preentrenó el modelo. Con pocos datos parecidos, conviene congelar y entrenar la cabeza; con muchos parecidos, ajuste fino de toda la red. Con pocos datos distintos, congelar el principio y ajustar el final; con muchos distintos, ajuste completo o desde cero. El círculo naranja marca dónde están las casillas de la oficina.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/09-transferencia.html#09-diagrama-2))

La práctica de esta sección hace la prueba de verdad: ResNet-18, preentrenada con ImageNet, frente a una red convolucional chica entrenada desde cero, con 50 dígitos de MNIST etiquetados. ImageNet son fotos en color de 224 × 224; los dígitos son grises de 28 × 28. Para que entren, se agrandan a 112 × 112, se repite el gris en los tres canales y se normalizan con la media y la desviación de ImageNet, el preprocesamiento con que se entrenó la red.

### Práctica (en la terminal): ResNet-18 con 50 dígitos, en tu computadora

Vas a comparar tres caminos con las mismas 50 imágenes: una red chica desde cero, ResNet-18 congelada con una cabeza nueva y ResNet-18 con ajuste fino completo. La primera vez, PyTorch descarga los pesos de ResNet-18 (unos 45 MB). Entra a `digitos` y activa el entorno; PyTorch ya quedó instalado en el capítulo 06.

```
# Windows
cd $HOME\digitos
.venv\Scripts\activate

# macOS y Linux
cd ~/digitos
source .venv/bin/activate
```

1. Guarda este programa como `transferencia.py` dentro de `digitos`:

```
"""Transferencia de aprendizaje con 50 dígitos (capítulo 09).
Compara tres caminos con las mismas 50 imágenes etiquetadas (5 por dígito):
  1. una red convolucional chica entrenada desde cero,
  2. ResNet-18 preentrenada con ImageNet, congelada, como extractor de características,
  3. ResNet-18 con ajuste fino de toda la red y una tasa de aprendizaje baja.
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

torch.manual_seed(42)
POR_DIGITO = int(sys.argv[1]) if len(sys.argv) > 1 else 5   # 5 por dígito = 50 imágenes
TAM = 112                                                   # lado de la imagen que entra a la red
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # normalización con la que se entrenó en ImageNet
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def preparar(x):
    """28x28 en gris (0-255) -> 112x112 en 3 canales, normalizada como las fotos de ImageNet."""
    x = torch.tensor(x, dtype=torch.float32).div(255).unsqueeze(1)
    x = F.interpolate(x, size=TAM, mode="bilinear", align_corners=False)
    return (x.repeat(1, 3, 1, 1) - MEDIA) / DESV

d = np.load("datos/mnist.npz")
rng = np.random.default_rng(42)
idx = np.concatenate([rng.permutation(np.flatnonzero(d["y_train"] == k))[:POR_DIGITO] for k in range(10)])
X, Y = preparar(d["x_train"][idx]), torch.tensor(d["y_train"][idx], dtype=torch.long)
ip = rng.permutation(len(d["y_test"]))[:1000]
Xp, Yp = preparar(d["x_test"][ip]), torch.tensor(d["y_test"][ip], dtype=torch.long)
print(f"{len(X)} imágenes para entrenar, {len(Xp)} para medir")

def exactitud(modelo, x, y):
    modelo.eval()
    with torch.no_grad():
        pred = torch.cat([modelo(x[i:i + 100]).argmax(1) for i in range(0, len(x), 100)])
    return (pred == y).float().mean().item()

def entrenar(modelo, opt, x, y, epocas, bn_fija=False):
    for _ in range(epocas):
        modelo.train()
        if bn_fija:                       # con tan pocos datos, la normalización por lotes queda fija
            for m in modelo.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        orden = torch.randperm(len(x))
        for i in range(0, len(x), 25):
            b = orden[i:i + 25]
            perdida = F.cross_entropy(modelo(x[b]), y[b])
            opt.zero_grad()
            perdida.backward()
            opt.step()

def resnet():
    return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# 1. Desde cero
t = time.time()
chica = nn.Sequential(
    nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(32 * 14 * 14, 64), nn.ReLU(), nn.Linear(64, 10))
entrenar(chica, torch.optim.Adam(chica.parameters(), 1e-3), X, Y, 40)
print(f"1. Desde cero:            {exactitud(chica, Xp, Yp):6.1%}  ({time.time() - t:.0f} s)")

# 2. Extraer características: la red congelada calcula 512 números por imagen una sola vez
t = time.time()
base = resnet()
base.fc = nn.Identity()
for p in base.parameters():
    p.requires_grad = False
base.eval()
with torch.no_grad():
    F_ent = base(X)
    F_pru = torch.cat([base(Xp[i:i + 100]) for i in range(0, len(Xp), 100)])
cabeza = nn.Linear(512, 10)
entrenar(cabeza, torch.optim.Adam(cabeza.parameters(), 1e-3), F_ent, Y, 200)
print(f"2. Congelada + cabeza:    {exactitud(cabeza, F_pru, Yp):6.1%}  ({time.time() - t:.0f} s)")

# 3. Ajuste fino: toda la red se entrena, el cuerpo con una tasa diez veces menor que la cabeza
t = time.time()
fina = resnet()
fina.fc = nn.Linear(512, 10)
cuerpo = [p for n, p in fina.named_parameters() if not n.startswith("fc.")]
opt = torch.optim.Adam([{"params": cuerpo, "lr": 1e-4}, {"params": fina.fc.parameters(), "lr": 1e-3}])
entrenar(fina, opt, X, Y, 15, bn_fija=True)
print(f"3. Ajuste fino:           {exactitud(fina, Xp, Yp):6.1%}  ({time.time() - t:.0f} s)")
```

2. Córrelo. Con 50 imágenes tarda menos de un minuto, casi todo en el ajuste fino:

```
# Windows
python transferencia.py

# macOS y Linux
python3 transferencia.py
```

3. Repite con 20 imágenes por dígito (`python transferencia.py 20`, o `python3` en macOS y Linux) y compara. Esta vez tarda unos tres minutos.

**Qué observar:** con 50 imágenes, la red chica desde cero acierta el 64,5 % de los 1.000 dígitos de prueba; ResNet-18 congelada con una cabeza nueva, el 78,0 %, y con ajuste fino, el 77,5 %. Con tan pocos ejemplos, congelar ya da casi todo, y en segundos. Con 200 imágenes (20 por dígito), la red desde cero sube al 86,3 %, la congelada al 87,2 % y el ajuste fino al 94,7 %: con más datos, descongelar paga. Es el mapa de la figura anterior: pocos datos, congelar; más datos, ajustar. Y ResNet-18 nunca vio un dígito: aprendió con fotos de perros, autos y tazas. Con otra versión de PyTorch las cifras pueden variar en algún punto, y los tiempos dependen del procesador.

## Dónde encontrar modelos: los repositorios de modelos y sus licencias

Un modelo preentrenado son dos cosas: el código que define la arquitectura y un archivo de pesos, el resultado de un entrenamiento que alguien pagó. Hay varios **repositorios de modelos** (*model hubs*) públicos, a noviembre de 2026:

- **torchvision.models**, dentro de PyTorch: arquitecturas clásicas de visión (ResNet, MobileNet, EfficientNet, ViT) con pesos de ImageNet. Se cargan con una línea, `models.resnet18(weights=...)`, y la documentación de cada una dice su exactitud, su tamaño y el preprocesamiento que espera.
- **Hugging Face Hub**: el repositorio más grande, con modelos de visión, texto, audio y más, cada uno con su **tarjeta de modelo** (*model card*), una ficha que dice con qué datos se entrenó, para qué sirve, sus límites y su licencia. La idea de la tarjeta viene de un artículo de Margaret Mitchell y otros de 2019.
- **timm** (*PyTorch Image Models*), una biblioteca con cientos de arquitecturas de visión preentrenadas, publicada también en Hugging Face.
- **Kaggle Models** y el **ONNX Model Zoo**, este último con modelos en el formato abierto ONNX, que corre fuera de PyTorch.

Antes de usar un modelo en un sistema de la oficina, hay que leer tres licencias distintas. La del **código**: la de torchvision es BSD de 3 cláusulas, muy permisiva. La de los **pesos**, que puede ser otra: la documentación de torchvision advierte que los pesos pueden tener sus propios términos, derivados de los datos con que se entrenaron, y que cada usuario debe comprobar si su uso está permitido. Y la de los **datos de entrenamiento**: los términos de ImageNet, por ejemplo, piden usar sus imágenes para investigación no comercial.

*Diagrama: **Antes de usar un modelo preentrenado.** Cinco preguntas, de arriba hacia abajo: qué tarea hace y qué entrada espera, qué licencias tienen el código, los pesos y los datos, cuánto pesa y cuánto tarda, cómo hay que preparar las imágenes y si de verdad mejora a una línea base con datos propios. A la derecha, cada respuesta para ResNet-18 de torchvision.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/09-transferencia.html#09-diagrama-3))

### Práctica (en el navegador): Leer la ficha de un modelo antes de usarlo

Vas a comparar lo que dicen dos fuentes sobre ResNet-18: la documentación de torchvision y una tarjeta de modelo de Hugging Face. Solo necesitas el navegador.

1. Abre la [página de ResNet-18 en torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). Busca `ResNet18_Weights.IMAGENET1K_V1` y anota la exactitud (*acc@1*), el número de parámetros, el tamaño del archivo y las transformaciones de inferencia.
2. Abre la [tarjeta de un ResNet-18 en Hugging Face](https://huggingface.co/microsoft/resnet-18). Anota la licencia (arriba, entre las etiquetas), el conjunto de datos y lo que dice la sección *Intended uses & limitations*.
3. Vuelve a la [lista de modelos de torchvision](https://docs.pytorch.org/vision/stable/models.html) y busca la advertencia sobre las licencias de los pesos.

**Qué observar:** torchvision informa 69,758 % de exactitud en ImageNet, 11.689.512 parámetros, 44,7 MB y un preprocesamiento preciso (redimensionar a 256, recortar al centro 224 × 224 y normalizar con la media [0,485; 0,456; 0,406] y la desviación [0,229; 0,224; 0,225]); la práctica anterior usa esa misma normalización. La página del modelo no dice la licencia de los pesos; la lista general avisa que puede depender de los datos de entrenamiento. La tarjeta de Hugging Face declara Apache 2.0 y el conjunto ImageNet-1k para otro archivo de pesos de la misma arquitectura. Dos fuentes de «ResNet-18», dos documentos distintos: antes de llevar un modelo a un sistema, se guarda de dónde salió cada archivo de pesos y bajo qué términos.

> **En la práctica.** **La receta de Paula.** Con las 200 casillas de Rosa, Paula probó primero lo más barato: la red convolucional del capítulo 06, congelada, con una cabeza nueva. Midió en las 500 de prueba, anotó el resultado como línea base y recién después descongeló el último bloque con una tasa diez veces menor. Bruno pidió una tabla con la licencia del código, la de los pesos y el origen de los datos de cada modelo que se probara; Paula la agregó a la carpeta del proyecto. Simón preguntó cuántas casillas más etiquetar; con la curva del laboratorio en la mano, acordaron 500 más, priorizando los pares difíciles que conoce Rosa: el 4 y el 9, el 1 y el 7, el 3 y el 8.

## El ajuste fino de modelos de lenguaje está en Modelos de IA

Todo lo de este capítulo vale también para el texto: los modelos de lenguaje grandes se preentrenan con enormes cantidades de texto y después se ajustan para una tarea, un estilo o un idioma. Ahí aparecen técnicas propias, como ajustar solo unas pocas matrices pequeñas agregadas al modelo en lugar de sus miles de millones de pesos (LoRA), y el ajuste con preferencias humanas. Se explican en [Modelos de IA](https://aaramirez.github.io/modelos-de-ia/temario.html).

## La idea clave

Las primeras capas de una red aprenden detectores generales, bordes, texturas y patrones, que sirven para casi cualquier imagen; las últimas se especializan. Por eso se puede tomar una red preentrenada con millones de imágenes y adaptarla con pocos datos propios. Extraer características congela el cuerpo y entrena solo una cabeza nueva: es rápido, barato y difícil de sobreajustar. El ajuste fino descongela capas y las sigue entrenando con una tasa baja, para adaptar sin olvidar. Cuantos menos datos propios hay, más gana el preentrenado. Y antes de usar un modelo se leen su tarjeta y sus licencias: la del código, la de los pesos y la de los datos. Partir de un modelo preentrenado es la opción por defecto; entrenar desde cero es la excepción.

## Pruébate

### Pruébate

- **¿Por qué las primeras capas de una red preentrenada con fotos sirven para dígitos escritos a mano?**
  Respuesta: Porque aprendieron detectores generales, como bordes, curvas y texturas, que aparecen en cualquier imagen; lo específico de las fotos está en las últimas capas.
- **¿Qué diferencia hay entre extraer características y ajuste fino?**
  Respuesta: Al extraer características, el cuerpo queda congelado y solo se entrena una cabeza nueva sobre sus salidas; en el ajuste fino se descongelan capas del cuerpo y se siguen entrenando con los datos propios.
- **¿Por qué extraer características es mucho más rápido que ajustar toda la red?**
  Respuesta: Porque el cuerpo no cambia y sus características se calculan una sola vez por imagen; después solo se entrenan los pocos pesos de la cabeza, sin recorrer el cuerpo en cada paso.
- **¿Qué pasa si haces ajuste fino con una tasa de aprendizaje alta, y cómo se llama?**
  Respuesta: Los primeros pasos, guiados por pocos ejemplos, sacan a los pesos del buen lugar al que llegaron con el preentrenamiento y la red pierde lo que sabía: es el olvido catastrófico.
- **Tienes 300 radiografías etiquetadas y un modelo preentrenado con fotos de ImageNet. ¿Qué estrategia empezarías probando?**
  Respuesta: Pocos datos y distintos a ImageNet: congelar las primeras capas, ajustar las últimas y la cabeza con una tasa baja, y aumentar datos; comparar siempre contra una línea base.
- **Un modelo de un repositorio tiene código con licencia BSD. ¿Ya puedes usarlo en un producto comercial?**
  Respuesta: No necesariamente: los pesos pueden tener otra licencia, y los datos con que se entrenaron pueden tener sus propios términos. Hay que revisar las tres cosas.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es el aprendizaje autosupervisado con imágenes (por ejemplo, SimCLR o DINO) y por qué produce modelos preentrenados sin etiquetas?
   Pista: busca «self-supervised learning vision DINO».
2. ¿Qué es la adaptación de dominio (*domain adaptation*) y en qué se diferencia del ajuste fino con datos etiquetados?
   Pista: busca «unsupervised domain adaptation».
3. ¿Qué es el aprendizaje con pocos ejemplos (*few-shot learning*) y cómo puede reconocer una clase con uno a cinco ejemplos?
   Pista: busca «few-shot learning prototypical networks».
4. ¿Qué decidió en 2021 el equipo de ImageNet sobre las caras de personas en sus imágenes, y por qué?
   Pista: busca «ImageNet face obfuscation 2021».
5. ¿Qué es un *foundation model* y quién propuso el término?
   Pista: busca «On the Opportunities and Risks of Foundation Models».

## Para saber más

### Para saber más

- [Transfer Learning for Computer Vision Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) · el tutorial oficial de PyTorch: extraer características y ajuste fino con ResNet-18, en inglés
- [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792) · el artículo de Yosinski y otros que midió qué capas se transfieren, en inglés
- [torchvision: Models and pre-trained weights](https://docs.pytorch.org/vision/stable/models.html) · la lista de modelos de torchvision, con su exactitud y la nota sobre licencias, en inglés
- [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) · el artículo de Mitchell y otros que propuso las tarjetas de modelo, en inglés
- [Deep Learning, capítulo 15: Representation Learning](https://www.deeplearningbook.org/contents/representation.html) · el libro de Goodfellow, Bengio y Courville; la sección 15.2 trata la transferencia, en inglés
