---
titulo: "Redes convolucionales y visión"
curso: "Aprendizaje profundo"
posicion: "Capítulo 06 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Redes convolucionales y visión

*Una red densa mira cada píxel por separado y tiene que aprender el mismo trazo en cada lugar de la imagen. Una red convolucional pasa un filtro chico por toda la imagen y reusa sus pesos en cada posición. Con eso, la red de dígitos acierta más con muchos menos pesos, y la misma idea sostiene la visión por computador desde 2012.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html.

## Por qué una red densa no sirve para imágenes

Rosa Duarte llegó a la reunión con un fajo de formularios marcados en amarillo. «Mira estos», le dijo a Paula. «La gente no escribe en el centro de la casilla. Unos se pegan a la izquierda, otros se salen por arriba». Bruno Salgado confirmó que el escáner recorta y centra cada casilla, pero que el centrado no es perfecto: un dígito puede quedar corrido uno o dos píxeles. Paula hizo la prueba con una red densa: con los dígitos de prueba de MNIST corridos tres píxeles a la derecha, su exactitud se desplomó a la mitad.

La causa está en cómo mira una **red densa** (*dense network*). Cada neurona de la capa oculta tiene un peso para cada píxel: aprende una plantilla de la imagen entera, con cada trazo en un lugar fijo. Si el 7 se corre dos píxeles, a cada neurona le llegan otros números, aunque para una persona sea el mismo 7. La red tiene que aprender por separado el 7 de la izquierda, el del centro y el de la derecha.

> **Imagínalo así.** Imagina que buscas a un amigo en una foto de un estadio. No memorizas cómo se ve cada asiento: llevas en la cabeza una idea de su cara y la vas pasando por toda la foto, fila por fila, hasta que algo coincide. La plantilla es la misma en cada asiento. Una red densa, en cambio, tendría que aprender una cara distinta para cada asiento del estadio.

El segundo problema es el tamaño. Una foto de 224 × 224 píxeles en color tiene 150.528 números: una capa densa de mil neuronas tendría 150 millones de pesos, la receta del **sobreajuste** (*overfitting*) del capítulo 5.

El tercer problema es que la red densa ignora la geometría: si se barajaran los píxeles de todas las imágenes con el mismo orden, aprendería igual de bien. Pero en una imagen los vecinos importan: un borde es un píxel claro junto a uno oscuro.

Las imágenes tienen dos propiedades que una buena arquitectura debería aprovechar:

- **Localidad**: lo que define un patrón chico (un borde, una esquina, la punta de un trazo) está en un vecindario de pocos píxeles.
- **Invariancia a la traslación** (*translation invariance*): un borde es un borde en la esquina o en el centro; un 7 es un 7 aunque esté corrido.

*Diagrama: **Capa densa y capa convolucional sobre el mismo 7.** A la izquierda, la capa densa conecta cada píxel con cada una de sus 64 neuronas: 12.608 pesos. A la derecha, un filtro de 3 × 3 recorre la imagen (el recuadro verde es una posición; el punteado, la siguiente): ocho filtros cuestan 80 pesos, y si el dígito se corre, el mapa se corre con él.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html#06-diagrama-1))

La **red neuronal convolucional** (*convolutional neural network*, CNN) se diseñó para eso. Su idea viene, en parte, de la biología: en 1959 y 1962, David Hubel y Torsten Wiesel encontraron en la corteza visual del gato neuronas que responden a bordes con cierta orientación en una zona chica del campo visual, y otras que responden al mismo borde en una zona más amplia. En 1980, Kunihiko Fukushima propuso el **neocognitrón**, que imitaba esa jerarquía; Yann LeCun la entrenó con retropropagación en 1989.

## La convolución: un filtro que recorre la imagen

Una **convolución** (*convolution*) en una red es una operación muy simple. Se toma un **filtro** (*filter*), también llamado **núcleo** (*kernel*): una cuadrícula chica de pesos, por ejemplo de 3 × 3. Se apoya sobre la esquina de la imagen, se multiplica cada peso por el píxel que tiene debajo, y se suman los nueve productos más un sesgo. Ese número es la primera casilla de la salida. Después se corre el filtro un píxel a la derecha y se repite, fila por fila, hasta cubrir la imagen.

> **Imagínalo así.** Piensa en una lupa con una mancha de tinta pintada en el vidrio. La pasas por una página y, en cada posición, anotas cuánto se parece lo que ves al dibujo de la lupa. Al final tienes una hoja nueva, del tamaño de la página, que dice «aquí hay algo parecido, aquí no». Esa hoja es el mapa de características; la lupa es el filtro.

La salida es otra imagen, más chica, que se llama **mapa de características** (*feature map*) o **mapa de activación** (*activation map*). Cada casilla del mapa dice cuánto se parece el vecindario correspondiente al patrón del filtro: es grande cuando coinciden, cerca de cero cuando no hay nada, y negativa cuando el vecindario es el opuesto del filtro. La zona de la entrada que mira una casilla de salida se llama su **campo receptivo** (*receptive field*).

Con números: si el filtro tiene pesos $k_{u,v}$ y la imagen tiene píxeles $x_{i,j}$, la casilla $(i, j)$ de la salida es

$$
z_{i,j} = b + \sum_{u=0}^{2} \sum_{v=0}^{2} k_{u,v}\, x_{i+u,\, j+v}
$$

Es la misma suma ponderada de la neurona del capítulo 1, con dos diferencias: cada neurona del mapa mira solo nueve píxeles vecinos, y **todas las neuronas del mapa usan los mismos nueve pesos**. A eso se le llama **compartir pesos** (*weight sharing*), y es el corazón de la arquitectura.

*Diagrama: **Cómo se calcula una convolución.** Arriba, una imagen de 6 × 6 con un trazo curvo (1 = tinta), un filtro de borde vertical con columnas −1, 0 y +1, y el mapa de salida de 4 × 4. La ventana verde de la esquina multiplica sus nueve píxeles por los nueve pesos y suma 2: a la derecha de esa ventana hay más tinta que a la izquierda. Verde es positivo y naranja, negativo: los dos lados del trazo salen con signos opuestos. A la derecha, el tamaño de la salida; abajo, los canales.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html#06-diagrama-2))

Un detalle de nombres: lo que las bibliotecas de redes llaman convolución es, en rigor, una **correlación cruzada** (*cross-correlation*). La convolución de los matemáticos da vuelta el filtro antes de aplicarlo. Como los pesos se aprenden, da igual: la red aprende el filtro ya dado vuelta.

Los programas de edición de fotos usan filtros elegidos a mano desde hace décadas para desenfocar o detectar bordes; esa visión «clásica» está en [Visión por computador](https://aaramirez.github.io/vision-por-computador/temario.html). Lo nuevo de una CNN es que la red aprende los pesos con retropropagación.

> **Laboratorio interactivo: Dibuja un filtro de 3×3 y aplícalo a una imagen: bordes, desenfoque, relieve**
>
> Elige un dígito de MNIST o las figuras geométricas, y un filtro de partida. Toca un píxel del mapa de salida para ver sus nueve productos y su suma. Después escribe tus propios pesos: prueba un filtro de borde diagonal, y uno cuyos pesos no sumen cero. Cambia el paso a 2 y el relleno a «same», y mira cómo cambia el tamaño del mapa. Termina activando la ReLU.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html#06-lab-1

En el laboratorio, un filtro cuyos pesos suman cero (los bordes, el contorno) da cero en las zonas parejas y solo responde donde algo cambia; uno de pesos positivos que suman 1 (el desenfoque) conserva el brillo y suaviza. La ReLU se queda con la mitad positiva de la respuesta. Filtro, sesgo y activación: eso es una capa convolucional.

## Paso, relleno y canales

Tres decisiones definen la forma de una capa convolucional.

El **paso** (*stride*) es cuántos píxeles avanza el filtro en cada movimiento. Con paso 2 salta una posición de cada dos y el mapa sale con la mitad de lado: menos cálculo, menos detalle.

El **relleno** (*padding*) es un marco de ceros que se agrega alrededor de la imagen antes de convolucionar. Sin relleno (en las bibliotecas, `padding="valid"`), un filtro de 3 × 3 no puede centrarse en el borde, y la salida pierde un píxel por lado: de 14 × 14 a 12 × 12. Con un marco de un píxel (`padding="same"`), la salida conserva el tamaño de la entrada y los píxeles del borde cuentan tanto como los del centro.

La fórmula general, para una entrada de lado $n$, un filtro de lado $k$, relleno $p$ y paso $s$, es

$$
\text{salida} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1
$$

donde $\lfloor\ \rfloor$ significa redondear hacia abajo. Con $n = 14$, $k = 3$, $p = 0$ y $s = 1$ sale 12.

Los **canales** (*channels*) son la tercera dimensión. Una imagen en color tiene tres canales, rojo, verde y azul (RGB), así que es un bloque de alto × ancho × 3. Un filtro sobre esa imagen no es de 3 × 3 sino de 3 × 3 × 3: tiene 27 pesos, mira los tres colores a la vez y produce **un** mapa. Una capa convolucional tiene varios filtros, y cada uno produce su mapa: con 8 filtros, la salida es un bloque de 12 × 12 × 8, es decir, una «imagen» de 8 canales. La capa siguiente trata esos 8 mapas como sus canales de entrada, y sus filtros son de 3 × 3 × 8.

Por eso los pesos de una capa convolucional no dependen del tamaño de la imagen. Una capa de 16 filtros de 3 × 3 sobre 8 canales tiene $16 \times (3 \times 3 \times 8) + 16 = 1.168$ pesos, para una imagen de 6 × 6 o de 6.000 × 6.000.

### Práctica (en el navegador): Una red convolucional por dentro, en el CNN Explainer

El CNN Explainer, de investigadores de Georgia Tech, muestra en el navegador una CNN chica que clasifica fotos en diez clases. Es gratuito y no pide registro.

1. Abre [poloclub.github.io/cnn-explainer](https://poloclub.github.io/cnn-explainer/) y espera a que cargue la red.
2. Haz clic en uno de los mapas de la primera capa convolucional (`conv_1_1`). Mira la animación: el filtro de 3 × 3 recorre la imagen y cada posición produce un número.
3. Cuenta cuántos canales tiene la entrada y cuántos mapas salen de cada capa. Busca dónde aparecen las capas de `max_pool` y qué le pasa al tamaño de los mapas.
4. Cambia la imagen de entrada por otra clase y compara la última capa convolucional.

**Qué observar:** la entrada tiene tres canales (rojo, verde y azul) y cada mapa de la primera capa se parece a la foto con algo resaltado: bordes de un lado, un color, una textura. Después de cada *pooling*, los mapas tienen la mitad de lado. En las capas finales los mapas son tan chicos que ya no se reconoce la foto, pero sus valores cambian mucho de una clase a otra: ahí la red guarda «qué hay», no «dónde está». Los detalles de la interfaz pueden cambiar con las versiones del sitio.

## *Pooling* y la jerarquía de características: bordes, formas, objetos

Entre capas convolucionales suele ir una capa de ***pooling*** (agrupamiento). La más común es el **máximo por bloques** (*max pooling*): se parte cada mapa en bloques de 2 × 2 y de cada bloque se queda solo el valor más grande. El mapa sale con la mitad de alto y de ancho, y la capa no tiene pesos que aprender. La variante que promedia el bloque se llama ***average pooling***.

> **Imagínalo así.** Es como resumir un informe por capítulos. De cada sección no copias todo: anotas lo más importante que encontraste. El resumen pierde la posición exacta de cada frase, pero conserva que el tema apareció en esa sección. El *max pooling* hace eso con cada bloque de 2 × 2: anota «aquí apareció el borde, con esta fuerza» y olvida en cuál de los cuatro píxeles.

El *pooling* achica los mapas, y con ellos el cálculo; da tolerancia a corrimientos chicos, porque si el borde se mueve un píxel dentro del bloque el máximo es el mismo; y agranda el campo receptivo: después de un *pooling* de 2 × 2, un filtro de 3 × 3 de la capa siguiente cubre un vecindario de 6 × 6 de la imagen original, o más.

Ese crecimiento del campo receptivo produce una **jerarquía de características** (*feature hierarchy*). La primera capa, que ve vecindarios de 3 × 3, solo puede detectar cosas chicas: bordes, puntos, cambios de tono. La segunda combina esos bordes en vecindarios más grandes: trazos, curvas, esquinas, el cruce de un 4. Las capas más profundas combinan partes en objetos. En fotos, eso se ve como bordes, después texturas y partes (ojos, ruedas, hojas) y al final objetos enteros. Matthew Zeiler y Rob Fergus lo mostraron en 2014.

*Diagrama: **La red convolucional del laboratorio del lienzo, capa por capa.** De izquierda a derecha: la entrada de 14 × 14 (naranja), la primera capa convolucional con 8 mapas de 12 × 12 (verde), el *pooling* que los reduce a 6 × 6 (verde azulado), la segunda capa con 16 mapas de 6 × 6, otro *pooling* a 3 × 3, los 144 números aplanados, la capa densa de 10 neuronas (azul) y la softmax (rosa). Abajo, qué detecta cada nivel y los pesos de cada capa: 2.698 en total, la quinta parte de la red densa.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html#06-diagrama-3))

Así queda la forma típica de una CNN para clasificar: bloques de **convolución → ReLU → *pooling***, repetidos, que convierten la imagen en mapas cada vez más chicos y con más canales; después se **aplana** (*flatten*) el último bloque en una fila de números, y una o dos capas densas terminan en la softmax del capítulo 2. Todo se entrena junto, con la misma pérdida de entropía cruzada y la misma retropropagación: el gradiente pasa por la capa densa, por el *pooling* (solo hacia la casilla que tenía el máximo) y llega a cada peso de cada filtro, sumando su efecto en todas las posiciones donde se usó.

> **Laboratorio interactivo: Filtros que se ven aprender: los de la primera capa durante el entrenamiento con dígitos**
>
> Una CNN chica, de 8 filtros de 3 × 3, *max pooling* de 2 × 2 y una capa densa a 10, se entrena aquí mismo con los 1.500 dígitos de la muestra y se mide con los 500 de prueba (muestra de MNIST, LeCun, Cortes y Burges, 1998). Pulsa «Entrenar» y mira los filtros (arriba) y lo que ven en un dígito (abajo). Compara la curva de prueba con la línea de la red densa. Cambia el dígito y la semilla.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html#06-lab-2

En el laboratorio, la CNN llega al 93,2 % de exactitud en las 500 de prueba en 15 épocas, con 2.970 pesos. La red densa del capítulo 1, entrenada con las mismas 1.500 imágenes, llega al 89,4 % con 13.258. Menos pesos y mejor resultado: la arquitectura trae incorporado lo que la densa tenía que aprender, que un trazo es un trazo en cualquier lugar. Al principio los filtros son ruido; después de unas épocas varios se ordenan en una mitad positiva y otra negativa, que son detectores de bordes con una orientación, y sus mapas encienden los trazos que van en esa dirección. Las cifras pueden cambiar un poco con otra semilla.

### Práctica (en la terminal): La red convolucional en PyTorch, con los 60.000 dígitos

Vas a entrenar una CNN con la forma de LeNet y la red densa 784 → 64 → 10, tres épocas cada una, y a tomarles un examen con los dígitos corridos. Usa PyTorch, la biblioteca del capítulo 10; aquí basta con copiar el programa. Entra a `digitos`, activa el entorno e instala PyTorch para CPU (unos 200 a 300 MB; lo vas a reusar en los capítulos 7, 9 y 10).

```
# Windows
cd $HOME\digitos
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# macOS y Linux
cd ~/digitos
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

1. Guarda este programa como `convolucional.py` dentro de `digitos`. Lee los datos de `datos/mnist.npz`, el archivo del capítulo 1:

```
"""Capítulo 06: una red convolucional tipo LeNet frente a la red densa, con los 60.000 dígitos de MNIST."""
import time

import numpy as np
import torch
from torch import nn

torch.manual_seed(42)
d = np.load("datos/mnist.npz")
x_ent = torch.tensor(d["x_train"], dtype=torch.float32).unsqueeze(1) / 255  # (60000, 1, 28, 28)
x_pru = torch.tensor(d["x_test"], dtype=torch.float32).unsqueeze(1) / 255
y_ent = torch.tensor(d["y_train"], dtype=torch.long)
y_pru = torch.tensor(d["y_test"], dtype=torch.long)

densa = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
lenet = nn.Sequential(
    nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),   # 6 mapas de 28x28 -> 14x14
    nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(), nn.MaxPool2d(2),             # 16 mapas de 10x10 -> 5x5
    nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
    nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))

def exactitud(modelo, x, y):
    with torch.no_grad():
        return (modelo(x).argmax(1) == y).float().mean().item()

def entrenar(nombre, modelo, epocas=3):
    pesos = sum(p.numel() for p in modelo.parameters())
    print(f"\n{nombre}: {pesos:,} pesos".replace(",", "."))
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    for e in range(1, epocas + 1):
        t0 = time.time()
        orden = torch.randperm(60000)
        for i in range(0, 60000, 64):
            lote = orden[i:i + 64]
            perdida = nn.functional.cross_entropy(modelo(x_ent[lote]), y_ent[lote])
            opt.zero_grad()
            perdida.backward()
            opt.step()
        print(f"  época {e}: prueba {exactitud(modelo, x_pru, y_pru):.2%} ({time.time() - t0:.0f} s)")

entrenar("Red densa 784-64-10", densa)
entrenar("Convolucional tipo LeNet", lenet)

# El mismo examen, con los dígitos corridos 3 píxeles a la derecha
corridos = torch.roll(x_pru, shifts=3, dims=3)
print("\nCon los dígitos de prueba corridos 3 píxeles:")
print(f"  densa:         {exactitud(densa, corridos, y_pru):.2%}")
print(f"  convolucional: {exactitud(lenet, corridos, y_pru):.2%}")
```

2. Córrelo (tarda entre uno y cuatro minutos, según tu computadora):

```
# Windows
python convolucional.py

# macOS y Linux
python3 convolucional.py
```

3. Compara el número de pesos de cada red con su exactitud, y las dos cifras del examen con los dígitos corridos.

**Qué observar:** la red densa tiene 50.890 pesos y termina en 96,2 %; la convolucional tiene 61.706 y llega al 98,5 % en la tercera época, con 97,0 % ya en la primera. Casi todos sus pesos están en las tres capas densas del final (59.134): las dos capas convolucionales juntas tienen solo 2.572. Con los dígitos corridos tres píxeles, la densa cae al 49,0 % y la convolucional se queda en 90,0 %. Cada época de la CNN tarda más: cada filtro se aplica en cientos de posiciones. Las cifras pueden variar en el último decimal con otra versión de PyTorch.

## LeNet, AlexNet (2012), VGG y ResNet con sus conexiones residuales

La historia de las CNN es la historia de cómo se volvieron más profundas.

**LeNet.** Entre 1989 y 1998, Yann LeCun y su equipo en los laboratorios Bell entrenaron redes convolucionales para leer dígitos. La versión más citada, **LeNet-5**, de 1998, tiene dos capas convolucionales con filtros de 5 × 5, dos de submuestreo y tres densas: unos 60.000 pesos, con la forma de la red de la práctica. Llegó a leer una parte importante de los cheques de los bancos de Estados Unidos. Durante más de diez años, sin embargo, las CNN fueron una curiosidad: para fotos de verdad hacían falta más datos y más cálculo de los que había.

**ImageNet y AlexNet.** En 2009, el equipo de Fei-Fei Li publicó **ImageNet**, una base con millones de fotos etiquetadas, y desde 2010 organizó un concurso anual con 1,2 millones de imágenes de entrenamiento y 1.000 clases. La medida era el **error top-5** (*top-5 error*): la proporción de fotos en que la clase correcta no está entre las cinco respuestas más probables del modelo. En 2012, Alex Krizhevsky, Ilya Sutskever y Geoffrey Hinton presentaron **AlexNet**: 8 capas con pesos, 60 millones de parámetros, ReLU en vez de sigmoide, *dropout* y aumento de datos (los del capítulo 5), entrenada durante unos seis días en dos tarjetas gráficas. Bajó el error top-5 al 15,3 %, contra 26,2 % del segundo.

> **Un caso real.** El resultado de AlexNet en 2012 cambió el campo en pocos meses. Los mejores sistemas anteriores usaban características diseñadas a mano; AlexNet aprendía las suyas desde los píxeles y les ganaba por diez puntos. Desde entonces casi todos los equipos usaron redes convolucionales, y el entrenamiento con tarjetas gráficas (**GPU**, *Graphics Processing Unit*, unidad de procesamiento gráfico), que AlexNet había mostrado necesario, se volvió la norma. Muchos fechan ahí el comienzo de la ola actual del aprendizaje profundo.

**VGG.** En 2014, Karen Simonyan y Andrew Zisserman, de Oxford, usaron un solo ingrediente repetido: filtros de 3 × 3 apilados (dos seguidos ven un vecindario de 5 × 5 con menos pesos). Su **VGG-16**, de 16 capas y 138 millones de parámetros, bajó el error al 7,3 % y se volvió la red más copiada.

**El muro de la profundidad.** Si 16 capas son mejores que 8, ¿por qué no 50 o 100? Porque al apilar más capas pasaba algo raro: una red de 56 capas tenía **más** error que una de 20, y no solo en prueba, también en entrenamiento. No era sobreajuste: la red profunda no lograba aprender ni lo que aprendía la chica. Es la **degradación** (*degradation*), pariente del gradiente que se desvanece del capítulo 3.

**ResNet.** En 2015, Kaiming He, Xiangyu Zhang, Shaoqing Ren y Jian Sun, de Microsoft Research, propusieron un arreglo muy simple: la **conexión residual** (*residual connection*) o atajo. En un **bloque residual**, la entrada $x$ pasa por dos capas convolucionales, que calculan $F(x)$, y además salta por encima de ellas; la salida es $F(x) + x$.

> **Imagínalo así.** Piensa en corregir un texto con control de cambios. El corrector no reescribe el documento entero: marca solo lo que hay que cambiar, y el resto queda igual. Si una página no necesita cambios, no marca nada. Un bloque residual hace lo mismo: las capas aprenden la corrección $F(x)$, y si el bloque no aporta, basta con que $F(x)$ sea casi cero para que la entrada pase intacta.

Dos cosas cambian con el atajo. Agregar un bloque ya no puede empeorar la red, porque el bloque puede aprender a no hacer nada. Y en el pase hacia atrás, el gradiente tiene un camino directo por los atajos, sin multiplicarse por las derivadas de cada capa: llega vivo a las primeras capas, aunque haya cien. La **ResNet** ganó el concurso de 2015 con redes de hasta 152 capas y un error top-5 del 3,57 %, por debajo del 5,1 % que se estimó para una persona entrenada en esa tarea. La conexión residual hoy está en casi todas las redes profundas, incluido el Transformer de los modelos de lenguaje.

*Diagrama: **De LeNet a ResNet.** A la izquierda, el error top-5 del ganador de ImageNet cada año: 28,2 % y 25,8 % antes de las redes profundas, 15,3 % con AlexNet, y una caída hasta 3,6 % con ResNet, por debajo de la línea roja punteada del error humano estimado. Debajo, una ficha por arquitectura con sus capas, sus pesos y lo que aportó. A la derecha, un bloque residual: dos capas convolucionales calculan F(x), el atajo verde lleva x tal cual, y se suman.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html#06-diagrama-4))

Después llegaron redes livianas para el celular, como MobileNet (2017), y desde 2020 también se usan **Transformers para visión** (*Vision Transformer*, ViT), que parten la imagen en parches y aplican atención; están en [Modelos de IA](https://aaramirez.github.io/modelos-de-ia/temario.html). Muchos sistemas actuales mezclan las dos ideas. El capítulo 9 muestra cómo reusar una ResNet entrenada con ImageNet para un problema con pocos datos.

## Más allá de clasificar: detección y segmentación

Clasificar responde «qué hay en la imagen». Muchas aplicaciones necesitan más:

- **Detección de objetos** (*object detection*): qué objetos hay y dónde está cada uno, con un rectángulo alrededor (*bounding box*, caja delimitadora). Las familias más conocidas son R-CNN (2014) y sus sucesoras, que primero proponen regiones y después las clasifican, y YOLO (*You Only Look Once*, 2016), que predice todas las cajas de una sola pasada y es rápida para video.
- **Segmentación semántica** (*semantic segmentation*): una clase para cada píxel (calle, vereda, persona, cielo). Las redes totalmente convolucionales (FCN, 2015) y la U-Net (2015), creada para imágenes médicas, achican la imagen con convoluciones y *pooling* y después la vuelven a agrandar hasta el tamaño original.
- **Segmentación de instancias** (*instance segmentation*): separar cada objeto, no solo cada clase, como hace Mask R-CNN (2017).

Todas reusan un tronco convolucional con una «cabeza» distinta según la tarea. En la oficina, la detección haría lo que hoy hace el escáner: encontrar cada casilla en la hoja. El detalle está en [Visión por computador](https://aaramirez.github.io/vision-por-computador/temario.html).

## Qué mira la red: mapas de activación y de saliencia

Simón preguntó lo que pregunta cualquier jefe ante una caja negra: «¿Cómo sé que mira el número y no una mancha del papel?». Hay dos formas de asomarse.

La primera es mirar los **mapas de activación** de cada capa con una imagen concreta: qué filtros se encienden y dónde.

> **Laboratorio interactivo: Dibuja un dígito y mira las activaciones de cada capa hasta la predicción**
>
> Dibuja un dígito grande con el ratón o con el dedo, o pide uno de MNIST. Esta CNN, de dos capas convolucionales y 2.698 pesos, se entrenó con los 60.000 dígitos de MNIST y acierta el 97,8 % de los 10.000 de prueba. Debajo del lienzo verás los 8 mapas de la primera capa y los 16 de la segunda. Dibuja un 4 abierto y uno cerrado, un 7 con y sin raya, y compara qué mapas cambian.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/06-redes-convolucionales.html#06-lab-3

En el laboratorio, cada mapa de la primera capa reproduce el dígito con algunos trazos resaltados: unos marcan los bordes horizontales, otros los verticales o diagonales. Alguno queda casi siempre apagado: es un **filtro muerto**, uno cuya ReLU casi nunca se activó durante el entrenamiento y que la red dejó de usar. Los mapas de 6 × 6 de la segunda capa ya no parecen un dígito: son manchas que indican dónde aparece una combinación de trazos, como el cruce del 4 o la curva cerrada del 0. La CNN acierta más que la red densa de referencia (97,8 % contra 97,1 %) con la quinta parte de los pesos.

La segunda forma es preguntar al revés: ¿qué píxeles de la entrada, si cambiaran, cambiarían más la respuesta? Se calcula con el mismo gradiente de la retropropagación, pero con respecto a los píxeles en vez de los pesos. El resultado es un **mapa de saliencia** (*saliency map*), propuesto por Simonyan, Vedaldi y Zisserman en 2013: una imagen que brilla donde la red está mirando. Una versión más legible, **Grad-CAM** (2017), combina los mapas de la última capa convolucional pesados por su gradiente y produce un mapa de calor sobre la foto.

Estos mapas delatan atajos tramposos, como modelos publicados que clasificaban radiografías por una marca del hospital en la esquina. No son una explicación completa: muestran dónde mira la red, no por qué decide. La interpretabilidad de modelos en general se trata en [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html).

> **En la práctica.** **La CNN en la oficina.** Paula le mostró a Simón la prueba de los dígitos corridos: la red densa caía a la mitad y la convolucional seguía en el 90 %. Bruno hizo la cuenta que le importa: la CNN del lienzo tiene 2.698 pesos, cabe en unos pocos kilobytes y clasifica una casilla en una fracción de milisegundo en el procesador del servidor del escáner, sin tarjeta gráfica. Rosa probó con su colección de casos difíciles dibujados en el lienzo y anotó dos que la red confundía, un 4 muy abierto y un 1 con base larga. Acordaron pasar a la red convolucional, con el umbral de confianza para mandar a Rosa las dudosas, y juntar esas casillas difíciles para el capítulo 9.

## La idea clave

Una red convolucional reemplaza las conexiones de todos con todos por filtros chicos que recorren la imagen. Cada filtro es una suma ponderada de un vecindario, con los mismos pesos en cada posición, y su salida es un mapa que dice dónde aparece su patrón. Paso, relleno y canales definen la forma de cada capa; el *pooling* achica los mapas y agranda el campo receptivo, y por eso las capas sucesivas detectan bordes, después trazos y partes, después objetos. Con esa estructura, la red de dígitos acierta más con muchos menos pesos y tolera los corrimientos. Las conexiones residuales permitieron apilar cientos de capas. La idea de fondo es compartir pesos en el espacio: el mismo filtro detecta el mismo patrón en cualquier lugar de la imagen.

## Pruébate

### Pruébate

- **¿Por qué una red densa falla cuando el dígito se corre unos píxeles?**
  Respuesta: Porque cada neurona tiene un peso fijo para cada píxel y aprendió el trazo en un lugar. Si el dígito se corre, a cada neurona le llegan otros números, y la red tendría que haber aprendido esa posición por separado.
- **Una imagen de 28 × 28 pasa por una capa de 6 filtros de 5 × 5 sin relleno y con paso 1. ¿Qué tamaño tiene la salida y cuántos pesos tiene la capa?**
  Respuesta: (28 − 5)/1 + 1 = 24, así que 24 × 24 × 6. Pesos: 6 × (5 × 5 × 1) + 6 = 156.
- **¿Cuántos pesos tiene un filtro de 3 × 3 que se aplica a una entrada de 8 canales? ¿Y una capa con 16 de esos filtros?**
  Respuesta: Un filtro tiene 3 × 3 × 8 = 72 pesos más un sesgo. La capa tiene 16 × 72 + 16 = 1.168.
- **¿Qué hace el *max pooling* de 2 × 2 y cuántos pesos tiene?**
  Respuesta: Parte cada mapa en bloques de 2 × 2 y se queda con el máximo de cada uno: el mapa queda con la mitad de alto y de ancho. No tiene pesos.
- **¿Qué problema resolvieron las conexiones residuales de ResNet?**
  Respuesta: La degradación: al apilar muchas capas, la red empeoraba incluso en entrenamiento. Con el atajo, cada bloque solo aprende una corrección F(x) que se suma a la entrada, puede no hacer nada si no aporta, y el gradiente vuelve sin achicarse por el atajo.
- **¿Qué muestra un mapa de saliencia y qué no?**
  Respuesta: Muestra qué píxeles de la entrada cambiarían más la respuesta si se modificaran, es decir, dónde mira la red. No explica por qué decide lo que decide.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es una convolución dilatada (*dilated* o *atrous convolution*) y para qué se usa en segmentación?
   Pista: busca «dilated convolution DeepLab».
2. ¿Qué es una convolución de 1 × 1 y por qué la usan arquitecturas como GoogLeNet o ResNet si no mira vecinos?
   Pista: busca «1x1 convolution network in network».
3. ¿Qué hace una convolución separable en profundidad (*depthwise separable convolution*) y cuánto cálculo ahorra en MobileNet?
   Pista: busca el artículo de MobileNet de Howard y otros (2017).
4. ¿Qué es la equivarianza a la traslación y en qué se diferencia de la invariancia?
   Pista: busca «translation equivariance vs invariance CNN».
5. ¿Por qué la convolución de las bibliotecas se calcula como una multiplicación de matrices (*im2col*) y qué tiene que ver con las tarjetas gráficas?
   Pista: busca «im2col convolution GEMM».

## Para saber más

### Para saber más

- [CNN Explainer](https://poloclub.github.io/cnn-explainer/) · una CNN que se explora en el navegador, de Wang y otros (Georgia Tech), en inglés
- [Feature Visualization](https://distill.pub/2017/feature-visualization/) · qué detectan las neuronas de una CNN entrenada con fotos, de Olah, Mordvintsev y Schubert en Distill, en inglés
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) · el artículo de ResNet (2015), en inglés
- [Deep Learning, capítulo 9](https://www.deeplearningbook.org/contents/convnets.html) · las redes convolucionales en el libro de Goodfellow, Bengio y Courville, en inglés
- [MNIST en Hugging Face](https://huggingface.co/datasets/ylecun/mnist) · la base de dígitos del curso, en inglés
