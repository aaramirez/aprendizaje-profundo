---
titulo: "PyTorch en la práctica: tensores, entrenamiento y GPU"
curso: "Aprendizaje profundo"
posicion: "Capítulo 10 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/10-pytorch.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# PyTorch en la práctica: tensores, entrenamiento y GPU

*Todo lo que el curso hizo a mano, PyTorch lo hace en pocas líneas: tensores con forma, tipo y dispositivo, gradientes automáticos, datos en minilotes y un ciclo de entrenamiento de cinco líneas que es el mismo para una red chica y para una enorme. Este capítulo arma la red de dígitos completa, explica cuándo ayuda una GPU y deja una lista para depurar una red que no aprende.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/10-pytorch.html.

## Tensores: forma, tipo y dispositivo

Bruno Salgado tiene que poner la red en el servidor de formularios, y le hizo a Paula Medina tres preguntas de ingeniero: «¿en qué está escrita?», «¿necesito comprar una GPU?» y «si mañana cambia algo, ¿quién la vuelve a entrenar y cómo?». Hasta ahora la red vivió en laboratorios y en scripts sueltos. Para llevarla a un sistema, Paula la escribe completa en **PyTorch**, la biblioteca de aprendizaje profundo de código abierto que el laboratorio de IA de Facebook, hoy Meta, publicó en 2016 y que hoy gobierna la PyTorch Foundation, dentro de la Linux Foundation. Su competidora histórica es TensorFlow, de Google, y JAX es otra opción de Google muy usada en investigación; las ideas de este capítulo valen para las tres.

La pieza básica de PyTorch es el **tensor** (*tensor*): un arreglo de números con cualquier número de dimensiones. Un número suelto es un tensor de 0 dimensiones; una lista, de 1; una tabla, de 2; un lote de imágenes en gris, de 4.

> **Imagínalo así.** Piensa en una bodega de archivos. Un número es una ficha. Una fila de fichas es una gaveta; varias gavetas forman un cajón; varios cajones, un mueble; varios muebles, la bodega. Para encontrar una ficha das su dirección completa: mueble, cajón, gaveta, posición. Un tensor es la bodega, y su **forma** es cuántos muebles, cajones, gavetas y fichas tiene.

Cada tensor tiene tres atributos que hay que saber leer:

- **Forma** (*shape*): el tamaño de cada dimensión. Un minilote de 64 dígitos tiene forma `[64, 1, 28, 28]`: 64 imágenes, 1 canal (gris), 28 filas y 28 columnas. PyTorch ordena las imágenes así, lote, canales, alto y ancho (el orden NCHW). La salida de la red para ese minilote tiene forma `[64, 10]`: diez puntajes por imagen.
- **Tipo** (*dtype*): qué clase de número guarda. Los pesos y las imágenes van en `float32`, números con coma de 4 bytes. Las etiquetas van en `int64`, enteros. Para ahorrar memoria y tiempo en una GPU se usan `float16` y `bfloat16`, de 2 bytes, como se ve más abajo.
- **Dispositivo** (*device*): dónde vive el tensor, en la memoria del procesador (`cpu`) o en la de una tarjeta gráfica (`cuda`, `mps`). Dos tensores solo se pueden operar si están en el mismo dispositivo.

La mayoría de los errores de un principiante en PyTorch son errores de forma. Una capa densa espera que la última dimensión tenga el tamaño correcto; una convolución espera 3 o 4 dimensiones; una suma entre tensores de formas distintas funciona solo si las formas son compatibles según la **difusión** (*broadcasting*): se comparan desde la derecha, y cada par de tamaños debe ser igual o uno de ellos 1, que se «estira». Así se suma un sesgo de forma `[10]` a puntajes de forma `[64, 10]` sin copiarlo 64 veces.

> **Laboratorio interactivo: Formas de tensores: arma una operación y mira la forma que resulta, o el error que da**
>
> Una calculadora de formas que reproduce las reglas y los mensajes de error de PyTorch. Recorre los ejemplos del menú en orden: el primero falla, el segundo y el tercero lo arreglan. Después edita las formas tú mismo: cambia `64, 10` + `10` por `64, 10` + `64, 1`, prueba una convolución con relleno 0 y busca qué número poner en `view` para aplanar sin escribir 784.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/10-pytorch.html#10-lab-1

### Práctica (en la terminal): Tensores, gradientes y la pregunta por la GPU

Vas a crear tensores, ver su forma, tipo y dispositivo, pedirle a PyTorch una derivada y averiguar si tu computadora tiene una GPU que PyTorch pueda usar. Entra a `digitos` y activa el entorno; PyTorch ya quedó instalado en el capítulo 06.

```
# Windows
cd $HOME\digitos
.venv\Scripts\activate

# macOS y Linux
cd ~/digitos
source .venv/bin/activate
```

1. Guarda este programa como `tensores.py` dentro de `digitos`:

```
"""Tensores, autograd y dispositivo en diez minutos (capítulo 10)."""
import torch

# 1. Forma, tipo y dispositivo
lote = torch.rand(64, 1, 28, 28)                 # 64 imágenes de 1 canal de 28x28
print("forma:", lote.shape, "· tipo:", lote.dtype, "· dispositivo:", lote.device)
plano = lote.view(64, -1)                        # aplanar: PyTorch calcula el -1
print("aplanado:", plano.shape)
etiquetas = torch.tensor([5, 0, 4, 1])
print("etiquetas:", etiquetas.dtype)             # enteros de 64 bits
puntajes = torch.zeros(64, 10) + torch.arange(10)   # difusión: [64, 10] + [10]
print("difusión:", puntajes.shape, puntajes[0])

# 2. autograd: el grafo se arma solo mientras calculas
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(2.0)
y = torch.relu(w * x + b)                        # y = relu(3·2 + 1) = 7
y.backward()                                     # un recorrido hacia atrás
print("y =", y.item(), "· dy/dw =", w.grad.item(), "· dy/db =", b.grad.item())
y = torch.relu(w * x + b)
y.backward()                                     # sin borrar: los gradientes se suman
print("después de otro backward sin borrar: dy/dw =", w.grad.item())

# 3. ¿Hay GPU?
print("CUDA (NVIDIA):", torch.cuda.is_available())
print("MPS (Apple):", torch.backends.mps.is_available())
dispositivo = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
a = torch.rand(2000, 2000, device=dispositivo)
print("una matriz de 2000x2000 en:", a.device, "· ocupa", a.element_size() * a.nelement() / 1e6, "MB")
```

2. Córrelo:

```
# Windows
python tensores.py

# macOS y Linux
python3 tensores.py
```

**Qué observar:** el lote tiene forma `[64, 1, 28, 28]`, tipo `float32` y dispositivo `cpu`; aplanado queda en `[64, 784]`; las etiquetas son `int64`, y la suma de `[64, 10]` con `[10]` da `[64, 10]` sin copiar nada. La derivada de $y = \mathrm{ReLU}(w x + b)$ respecto de $w$ vale 2 (el valor de $x$) y respecto de $b$ vale 1, como en el grafo de la siguiente sección. El segundo `backward` sin borrar da 4: PyTorch **suma** los gradientes nuevos a los que ya había, y por eso el ciclo de entrenamiento los borra en cada vuelta. En un portátil sin tarjeta NVIDIA ni chip de Apple, CUDA y MPS salen `False` y la matriz queda en `cpu`: 2.000 × 2.000 números de 4 bytes son 16 MB. En una Mac con chip M, MPS sale `True`; en una computadora con tarjeta NVIDIA y el PyTorch con CUDA instalado, CUDA sale `True`.

## `autograd`: la retropropagación del capítulo 3, en una línea

En el capítulo 03, calcular los gradientes exigía recorrer el grafo de cómputo hacia atrás, nodo por nodo, aplicando la regla de la cadena. En la práctica de ese capítulo, `red_a_mano.py` lo hacía con numpy, y había que comprobarlo con diferencias finitas para confiar en el resultado. PyTorch lo hace solo. Su sistema de **diferenciación automática** se llama **`autograd`**.

> **Imagínalo así.** Un contador que anota cada movimiento en el libro diario, en orden, mientras ocurre. Al cierre del mes no tiene que reconstruir nada: recorre el libro desde el último asiento hacia el primero y sabe de dónde salió cada peso. `autograd` es ese libro diario de las operaciones.

Funciona así:

1. A los tensores que son pesos se les marca `requires_grad=True`. Las capas de `nn` lo hacen solas con sus parámetros.
2. Durante el pase hacia adelante, PyTorch anota cada operación en un grafo: qué entró, qué salió y cómo derivarla. El grafo se arma mientras el código corre (*define-by-run*), así que puede cambiar en cada ejecución: un `if` o un `for` de Python forman parte del modelo sin nada especial.
3. `perdida.backward()` recorre ese grafo hacia atrás y guarda en el atributo `.grad` de cada peso la derivada de la pérdida respecto de él.

*Diagrama: **El grafo que PyTorch anota para y = ReLU(w·x + b).** Con w = 3, x = 2 y b = 1. Las flechas azules son el pase hacia adelante: el producto da 6, la suma 7 y la ReLU 7. Las punteadas ámbar son el pase hacia atrás que hace `y.backward()`: la derivada empieza en 1, la ReLU la deja pasar porque 7 es positivo, la suma la reparte igual (b.grad = 1) y el producto la multiplica por x (w.grad = 2). Son los mismos números que imprime la práctica.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/10-pytorch.html#10-diagrama-1))

Dos detalles evitan sorpresas. Primero, los gradientes **se acumulan**: cada `backward` suma en `.grad`, no reemplaza. Es útil para juntar gradientes de varios minilotes cuando no caben juntos en memoria, pero obliga a borrarlos antes de cada paso con `opt.zero_grad()`. Segundo, para evaluar, o para usar el modelo ya entrenado, no hace falta anotar nada: dentro de `with torch.no_grad():` PyTorch no arma el grafo, lo que ahorra memoria y tiempo.

## `nn.Module`, `Dataset` y `DataLoader`

Un programa de entrenamiento en PyTorch tiene tres piezas que se pueden cambiar por separado.

- **`nn.Module`**: el modelo. Es una clase que guarda los parámetros y define el cálculo en su método `forward`. Las capas (`nn.Linear`, `nn.Conv2d`, `nn.ReLU`) son también módulos, y un módulo puede contener otros. Para redes en cadena alcanza con `nn.Sequential`: la red de referencia del curso, con imágenes de 28 × 28, es `nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))`, 50.890 pesos. `modelo.parameters()` entrega todos los pesos, que es lo que recibe el optimizador.
- **`Dataset`**: sabe cuántos ejemplos hay (`__len__`) y cómo entregar uno por su índice (`__getitem__`), ya convertido en tensores. Puede leer de un archivo, de una carpeta de imágenes o de una base de datos. torchvision trae listos los conjuntos clásicos, como `datasets.MNIST` (la base de dígitos de LeCun, Cortes y Burges, de 1998), y transformaciones para prepararlos.
- **`DataLoader`**: toma un `Dataset` y entrega minilotes. Baraja el orden en cada época (`shuffle=True`), junta los ejemplos en tensores de forma `[64, …]` y puede leer en varios procesos (`num_workers`) mientras el modelo calcula, para que la GPU no espere a los datos.

> **Imagínalo así.** En una cocina de restaurante, la despensa sabe qué ingredientes hay y entrega el que le pidan (el `Dataset`). El ayudante arma las bandejas con los ingredientes de cada pedido, de a varios a la vez y en el orden que convenga (el `DataLoader`). El cocinero solo cocina lo que le llega en la bandeja (el modelo). Si cambia el proveedor, cambia la despensa, no la receta.

*Diagrama: **De los archivos a la pérdida.** De izquierda a derecha: los archivos se leen con un `Dataset`, que entrega un ejemplo por índice; el `DataLoader` los baraja y arma minilotes; el modelo, un `nn.Module`, recibe un tensor de forma [64, 1, 28, 28] y devuelve uno de [64, 10]; la pérdida compara esa salida con las 64 etiquetas y da un solo número. Debajo de cada caja, la forma de lo que sale de ella.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/10-pytorch.html#10-diagrama-2))

## El ciclo de entrenamiento: pase hacia adelante, pérdida, `backward`, `step`

Con las tres piezas listas, entrenar es repetir el mismo **ciclo de entrenamiento** (*training loop*) para cada minilote:

```
for epoca in range(5):
    modelo.train()
    for x, y in cargador:                  # el siguiente minilote
        pred = modelo(x)                   # 1. pase hacia adelante
        perdida = criterio(pred, y)        # 2. la pérdida
        opt.zero_grad()                    # 3. borrar los gradientes viejos
        perdida.backward()                 # 4. pase hacia atrás
        opt.step()                         # 5. mover los pesos
```

Las cinco líneas de adentro son el curso entero. La primera es el pase hacia adelante del capítulo 01; la segunda, la pérdida del capítulo 02; la cuarta, la retropropagación del capítulo 03; la quinta, el optimizador del capítulo 04, que aplica la regla de SGD o de Adam a cada peso usando su `.grad`. Las técnicas del capítulo 05 entran por los costados: el *dropout* y la normalización van dentro del modelo, el decaimiento de pesos es un argumento del optimizador, y `modelo.train()` y `modelo.eval()` les avisan a esas capas si están entrenando o midiendo, porque el *dropout* se apaga y la normalización por lotes usa sus promedios guardados al medir.

> **Laboratorio interactivo: El ciclo de entrenamiento paso a paso, con cada línea de código resaltada mientras corre**
>
> La red de referencia entrenándose con 300 dígitos en la página, línea por línea, con descenso por gradiente (SGD) y tasa 0,1. Pulsa «Siguiente línea» seis veces y lee qué cambia con cada una: el minilote, la forma de `pred`, la pérdida, las barras del gradiente y cuánto se movieron los pesos. Después pulsa «Una época» diez veces y mira la curva. Por último, activa «Olvidar opt.zero_grad()», reinicia y repite: mira las barras del gradiente y la curva.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/10-pytorch.html#10-lab-2

Con `zero_grad`, la norma del gradiente vuelve a cero en cada vuelta, la pérdida baja de unos 2,3 (adivinar entre diez) a cerca de 0,5 y la exactitud con los 200 dígitos de prueba sube hasta rondar el 80 % en diez épocas. Sin `zero_grad`, cada minilote suma su gradiente al de todos los anteriores. Al principio parece que aprende más rápido, porque la suma empuja como un impulso enorme; pero las barras crecen sin parar, los pasos se alargan, la pérdida empieza a saltar y a subir, y la exactitud deja de mejorar y oscila. Lo traicionero es que el programa no da ningún error.

*Diagrama: **El ciclo de entrenamiento, una vuelta por minilote.** La rueda se recorre en el sentido de las agujas del reloj, empezando arriba: el siguiente minilote, el pase hacia adelante, la pérdida, borrar los gradientes, el pase hacia atrás y mover los pesos. Una época son todas las vueltas hasta agotar el cargador. A la derecha, lo que cambia entre una red chica y una enorme: el modelo, los datos y el dispositivo, nunca estas líneas.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/10-pytorch.html#10-diagrama-3))

## GPU: cuándo ayuda, memoria y precisión mixta

Una **GPU** (*graphics processing unit*, unidad de procesamiento gráfico) nació para dibujar millones de píxeles a la vez, y por eso tiene miles de núcleos simples que hacen la misma operación sobre muchos datos. Una red neuronal es, casi toda, multiplicación de matrices: el trabajo ideal para una GPU.

> **Imagínalo así.** Para mover una mudanza, un camión grande es mucho más rápido que un auto. Para llevar una carta, el auto gana: el camión tarda más en cargar y estacionar que en el viaje. La GPU es el camión: rinde con muchas operaciones juntas y pierde con pocas, porque copiar los datos a su memoria también lleva tiempo.

En PyTorch, usar la GPU es mover el modelo y cada minilote al mismo dispositivo con `.to(dispositivo)`. Hay tres familias de aceleradores, a noviembre de 2026:

- **CUDA**, la plataforma de NVIDIA, la más usada. `torch.cuda.is_available()` dice si hay una tarjeta y el PyTorch correcto. Las tarjetas de AMD se usan con ROCm, a través de la misma interfaz `cuda` de PyTorch.
- **MPS** (*Metal Performance Shaders*), en las Mac con chip de Apple: `torch.backends.mps.is_available()`.
- **CPU**, siempre disponible. La práctica de este curso instaló la versión de PyTorch solo para CPU, más liviana.

¿Cuándo ayuda? Con redes convolucionales, imágenes grandes y minilotes grandes, una GPU es muchas veces más rápida. Con la red de referencia de este curso, 50.890 pesos y minilotes de 64 dígitos, la diferencia es chica: la práctica del proyecto entrena cinco épocas con los 60.000 dígitos en unos 15 segundos en la CPU de un portátil. Bruno no necesita comprar una GPU para leer casillas: la red ya entrenada clasifica una casilla en una fracción de milisegundo. Sí la necesitaría para reentrenar con frecuencia una red grande como ResNet-18.

El límite práctico de una GPU es su **memoria** (*VRAM*), y se llena con cuatro cosas: los pesos, sus gradientes, el estado del optimizador (Adam guarda dos números más por peso) y las **activaciones** de cada capa, que se guardan durante el pase hacia adelante para usarlas en el pase hacia atrás. Con `float32`, los tres primeros suman unos 16 bytes por peso: ResNet-18, con 11,7 millones de pesos, ocupa unos 190 MB solo en eso. Las activaciones crecen con el tamaño del minilote, y por eso, cuando aparece el error de memoria insuficiente (*out of memory*), lo primero es bajar el tamaño del minilote.

La **precisión mixta** (*mixed precision*) ahorra memoria y tiempo: dentro de `torch.autocast`, PyTorch hace las multiplicaciones en `float16` o `bfloat16`, de 2 bytes, y deja en `float32` las operaciones que necesitan más exactitud. Las GPU modernas tienen circuitos dedicados, los núcleos tensoriales (*tensor cores*), que multiplican en esa precisión varias veces más rápido. Con `float16`, cuyos números muy chicos se redondean a cero, se agrega un `GradScaler` que agranda la pérdida antes del `backward` y achica los gradientes después.

## Depurar una red que no aprende: una lista de revisión

Una red con un error casi nunca se detiene con un mensaje: entrena, la pérdida baja un poco y la exactitud queda mediocre. Esta lista, en orden, encuentra la mayoría de los problemas:

1. **La pérdida inicial.** Con pesos al azar y diez clases, la entropía cruzada debe rondar ln 10 ≈ 2,30. La práctica del proyecto empieza en 2,306. Si empieza en 10 o en 0,1, algo está mal en la salida o en las etiquetas.
2. **Sobreajustar un minilote.** Entrena 200 pasos con un solo minilote de 32 ejemplos. Una red sana lo memoriza y la pérdida llega casi a cero. Si no llega, el error está en el modelo, la pérdida o el ciclo, no en los datos.
3. **Las formas.** Imprime `x.shape`, `pred.shape` e `y.shape` en el primer minilote. `F.cross_entropy` espera puntajes crudos, sin softmax, y etiquetas enteras de forma `[64]`; aplicar softmax antes de la pérdida no da error, pero entrena peor.
4. **Mirar los datos.** Dibuja diez imágenes con su etiqueta, ya preparadas como entran a la red. Imágenes y etiquetas barajadas por separado, normalizaciones dobles o imágenes negras aparecen enseguida.
5. **Las líneas del ciclo.** `zero_grad` en cada vuelta; `modelo.train()` para entrenar y `modelo.eval()` con `torch.no_grad()` para medir.
6. **La tasa de aprendizaje.** Muy chica, la pérdida casi no baja; muy grande, oscila, sube o se vuelve `nan` (*not a number*). Prueba valores que se multiplican por 10.
7. **Comparar con una línea base.** Una regresión logística o la capa softmax sola del capítulo 02: si la red no le gana, todavía no aprendió nada que valga la pena.

## Guardar y cargar el modelo; servirlo en producción está en IA en producción (MLOps)

Un modelo entrenado se guarda como su **`state_dict`**: un diccionario que asocia el nombre de cada parámetro con su tensor de pesos. `torch.save(modelo.state_dict(), "digitos.pt")` lo escribe en un archivo, y para usarlo se crea el mismo modelo vacío y se cargan los pesos con `load_state_dict(torch.load("digitos.pt"))`. Guardar solo los pesos, y no el objeto entero, separa el archivo del código que lo define y es la forma recomendada.

Dos cuidados. Si el entrenamiento se va a retomar, se guarda también el `state_dict` del optimizador, que tiene los promedios de Adam, y el número de época: eso es un **punto de control** (*checkpoint*). Y `torch.load` puede ejecutar código si el archivo trae objetos de Python, así que desde la versión 2.6 PyTorch carga por omisión solo tensores (`weights_only=True`); un archivo de pesos de origen desconocido se trata como un programa desconocido. Para correr el modelo fuera de Python o en otro tipo de equipo se lo **exporta**, por ejemplo al formato abierto ONNX. Servirlo detrás de una API, versionarlo y vigilar que siga acertando es tema de [IA en producción (MLOps)](https://aaramirez.github.io/mlops/temario.html).

> **Laboratorio interactivo: Proyecto: la red de dígitos del curso, completa en PyTorch, con su curva de pérdida**
>
> El programa del proyecto, con las líneas que corren resaltadas, y la misma red entrenándose en la página con la muestra de 1.500 dígitos. Entrena con Adam y 20 épocas y anota la exactitud de prueba. Reinicia con «SGD, lr = 0,1» y después con «SGD, lr = 0,001»: compara las curvas con el punto 6 de la lista de revisión. Mira también la brecha entre la curva de entrenamiento y la de prueba.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/10-pytorch.html#10-lab-3

Con Adam y 20 épocas, la red de la página llega al 89,4 % en los 500 dígitos de prueba de la muestra, con 95,6 % en los de entrenamiento: con solo 1.500 imágenes ya se ve la brecha del capítulo 05. Con SGD y tasa 0,1 llega al 88,6 %; con tasa 0,001, al 28,0 % después de 20 épocas, con la pérdida todavía en 2,09, muy cerca de donde empezó. Ningún error, ningún aviso: solo una red que no aprende.

### Práctica (en la terminal): El proyecto: la red de dígitos completa en PyTorch

Vas a entrenar la red de referencia con los 60.000 dígitos de MNIST, con un `Dataset` propio, un `DataLoader`, el ciclo de cinco líneas, la medición en cada época y el modelo guardado y vuelto a cargar. Entra a `digitos` y activa el entorno, como en la práctica anterior.

1. Guarda este programa como `proyecto.py` dentro de `digitos`. Lee los datos de `datos/mnist.npz`, el archivo del capítulo 01:

```
"""La red de dígitos del curso, completa en PyTorch (capítulo 10): datos, modelo, ciclo, medición y guardado."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
dispositivo = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("dispositivo:", dispositivo)

class Digitos(torch.utils.data.Dataset):
    """Un Dataset dice cuántos ejemplos hay y entrega uno por índice."""
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32).div(255).unsqueeze(1)   # [N, 1, 28, 28], de 0 a 1
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

d = np.load("datos/mnist.npz")                         # el archivo del capítulo 01
ent, pru = Digitos(d["x_train"], d["y_train"]), Digitos(d["x_test"], d["y_test"])
# El DataLoader arma los minilotes y baraja en cada época
cargador_ent = torch.utils.data.DataLoader(ent, batch_size=64, shuffle=True)
cargador_pru = torch.utils.data.DataLoader(pru, batch_size=1000)

# Modelo: la red de referencia con 784 entradas (50.890 pesos)
modelo = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10)).to(dispositivo)
print("pesos:", sum(p.numel() for p in modelo.parameters()))
opt = torch.optim.Adam(modelo.parameters(), lr=0.001)

def medir(modelo, cargador):
    modelo.eval()
    aciertos, perdida = 0, 0.0
    with torch.no_grad():                              # sin grafo: más rápido y sin memoria extra
        for x, y in cargador:
            x, y = x.to(dispositivo), y.to(dispositivo)
            pred = modelo(x)
            perdida += F.cross_entropy(pred, y, reduction="sum").item()
            aciertos += (pred.argmax(1) == y).sum().item()
    return perdida / len(cargador.dataset), aciertos / len(cargador.dataset)

p, e = medir(modelo, cargador_pru)
print(f"sin entrenar: pérdida de prueba {p:.3f}, exactitud {e:.2%}")
t0 = time.time()
for epoca in range(1, 6):
    modelo.train()
    for x, y in cargador_ent:                          # el ciclo de entrenamiento
        x, y = x.to(dispositivo), y.to(dispositivo)
        pred = modelo(x)
        perdida = F.cross_entropy(pred, y)
        opt.zero_grad()
        perdida.backward()
        opt.step()
    p, e = medir(modelo, cargador_pru)
    print(f"época {epoca}: pérdida de prueba {p:.3f}, exactitud {e:.2%} ({time.time() - t0:.0f} s)")

# Guardar solo los pesos (state_dict) y cargarlos en un modelo nuevo
torch.save(modelo.state_dict(), "digitos.pt")
otro = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10)).to(dispositivo)
otro.load_state_dict(torch.load("digitos.pt", map_location=dispositivo))
print(f"cargado de digitos.pt: exactitud {medir(otro, cargador_pru)[1]:.2%}")
```

2. Córrelo:

```
# Windows
python proyecto.py

# macOS y Linux
python3 proyecto.py
```

3. Cambia `lr=0.001` por `lr=0.1` y vuelve a correrlo. Después vuelve a `0.001`, borra la línea `opt.zero_grad()` y córrelo otra vez.

**Qué observar:** sin entrenar, la red acierta el 10,88 % con una pérdida de 2,306, lo que da adivinar entre diez dígitos. Después de la primera época llega al 93,35 % y tras la quinta al 96,80 %, en unos 15 segundos de CPU; es la cifra de alrededor de 97 % que el curso esperaba para esta red. El modelo vuelto a cargar desde `digitos.pt` da exactamente el mismo 96,80 %: el archivo tiene todo lo que la red aprendió, unos 200 KB. Con `lr=0.1`, Adam da pasos demasiado grandes: la exactitud sube al 76,61 % en la segunda época y después empeora hasta el 69,53 %. Sin `zero_grad` pasa algo parecido: queda en 70,16 % y la pérdida de prueba sube época a época, de 0,891 a 1,254. En los dos casos el programa corre sin un solo aviso. Con otra versión de PyTorch o con GPU, las cifras pueden variar en el último decimal.

> **En la práctica.** **Las respuestas para Bruno.** Paula le contestó las tres preguntas con el proyecto en la mano. Está escrita en PyTorch, en un solo programa que cualquiera del equipo puede leer: datos, modelo, ciclo y guardado. No hace falta GPU: la red de referencia clasifica los 360.000 dígitos de un mes en segundos en la CPU del servidor, y el modelo convolucional ajustado del capítulo 09 tampoco la necesita para clasificar; solo para reentrenar rápido. Y para que alguien pueda volver a entrenarla, el programa fija la semilla, guarda el `state_dict` con la fecha y la exactitud de prueba en el nombre, y el equipo de Rosa sigue etiquetando las casillas dudosas que llegan a revisión: son exactamente los ejemplos que la próxima versión necesita.

## La idea clave

En PyTorch todo es un tensor con forma, tipo y dispositivo, y la mayoría de los errores son de forma. `autograd` anota cada operación mientras corre y, con un `backward`, deja en `.grad` la derivada de la pérdida respecto de cada peso: la retropropagación del capítulo 03 en una línea, con gradientes que se suman hasta que se borran. El modelo es un `nn.Module`, los datos llegan por un `Dataset` y un `DataLoader`, y el ciclo de entrenamiento son cinco líneas: pase hacia adelante, pérdida, `zero_grad`, `backward` y `step`. Una GPU ayuda cuando hay muchas operaciones grandes y su memoria es el límite; la precisión mixta la estira. Cuando una red no aprende, se revisa en orden: pérdida inicial, un minilote sobreajustado, formas, datos, ciclo y tasa. El ciclo de entrenamiento de cinco líneas es el mismo para una red pequeña y para un modelo enorme.

## Pruébate

### Pruébate

- **Un minilote de 32 imágenes en color de 224 × 224, ¿qué forma tiene en PyTorch?**
  Respuesta: [32, 3, 224, 224]: lote, canales, alto y ancho.
- **¿Por qué `nn.Linear(784, 64)` da error con un tensor de forma [64, 1, 28, 28], y cómo se arregla?**
  Respuesta: Porque la capa espera 784 números en la última dimensión y recibe 28; se arregla aplanando antes con `nn.Flatten()` o `x.view(64, -1)`, que deja la forma [64, 784].
- **¿Qué pasa si se olvida `opt.zero_grad()` en el ciclo?**
  Respuesta: Los gradientes de cada minilote se suman a los de los anteriores, cada paso sigue una dirección vieja y la red aprende mal, sin que el programa dé ningún error.
- **¿Para qué sirve `with torch.no_grad():` al medir?**
  Respuesta: Para que PyTorch no arme el grafo de cómputo: al medir no hace falta derivar, y así se ahorra memoria y tiempo.
- **Una red de 10 clases empieza el entrenamiento con una pérdida de 9,5. ¿Qué sospechas?**
  Respuesta: Que algo está mal en la salida, en la pérdida o en las etiquetas: con pesos al azar debería rondar ln 10 ≈ 2,30.
- **¿Por qué se recomienda guardar el `state_dict` y no el modelo entero?**
  Respuesta: Porque guarda solo los tensores de pesos con sus nombres, separado del código que define la red: es más portable y no depende de cómo estaba escrito el programa al guardarlo.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué hace `torch.compile` y cuánto puede acelerar un modelo sin cambiar el ciclo de entrenamiento?
   Pista: busca «torch.compile tutorial».
2. ¿Cuántos bits dedican `float16` y `bfloat16` al exponente y a la mantisa, y qué consecuencia tiene esa diferencia al entrenar?
   Pista: busca «bfloat16 vs float16 exponent bits».
3. ¿Qué es el entrenamiento distribuido con datos en paralelo (*DistributedDataParallel*) y cómo reparte un minilote entre varias GPU?
   Pista: busca «PyTorch DDP tutorial».
4. ¿Qué es la cuantización de un modelo a 8 bits y por qué acelera la inferencia en CPU?
   Pista: busca «post-training quantization int8».
5. ¿Qué es el formato `safetensors` y qué problema de seguridad de los archivos `.pt` resuelve?
   Pista: busca «safetensors pickle security».

## Para saber más

### Para saber más

- [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) · el tutorial oficial de PyTorch: tensores, datos, modelos, autograd, optimización y guardado, en inglés
- [Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html) · la documentación de torch.autocast y GradScaler, en inglés
- [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) · state_dict, puntos de control y carga entre dispositivos, en inglés
- [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) · la lista de Andrej Karpathy para entrenar y depurar redes, en inglés
- [Deep Learning, capítulo 11: Practical Methodology](https://www.deeplearningbook.org/contents/guidelines.html) · el libro de Goodfellow, Bengio y Courville, sobre cómo diagnosticar y mejorar un modelo, en inglés
