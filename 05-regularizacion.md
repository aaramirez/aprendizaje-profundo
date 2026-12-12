---
titulo: "Regularización: dropout, normalización, aumento de datos y parada temprana"
curso: "Aprendizaje profundo"
posicion: "Capítulo 05 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Regularización: dropout, normalización, aumento de datos y parada temprana

*Una red con miles de pesos y pocos ejemplos aprende de memoria. Este capítulo muestra cómo se nota en las curvas y las técnicas que la frenan: penalizar los pesos, apagar neuronas al azar, normalizar, inventar ejemplos nuevos y parar a tiempo.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html.

## Sobreajuste en redes grandes: la curva de validación que sube

Al final del capítulo 4, la red de referencia de Paula Medina acertaba el 95,2 % de los 1.500 dígitos con que entrenó y el 89,4 % de los 500 que nunca vio. Esos casi seis puntos de diferencia son una señal conocida: la red aprendió algo que vale para sus ejemplos y no para los demás. Rosa Duarte, la coordinadora de los transcriptores, le trae además una noticia que empeora el panorama. Cuando llegue el momento de ajustar la red a los formularios reales de Trámites Ejemplo, su equipo podrá etiquetar unos cientos de casillas, no decenas de miles.

Paula decide ensayar ese escenario antes de que llegue. Entrena la red 196-64-10 con solo 200 dígitos de la muestra, 20 de cada clase, y separa otros 500 que la red no ve para vigilarla. Lo que antes era una diferencia ahora es un abismo: después de 40 épocas, la pérdida de entrenamiento es 0,014, casi perfecta, y la de esos 500 dígitos es 0,649. Peor aún: la pérdida de los 500 llegó a su mínimo, 0,573, en la época 14, y desde ahí no ha dejado de subir.

> **Imagínalo así.** Un estudiante prepara un examen con las 200 preguntas de los exámenes de años anteriores. Al principio aprende los temas. Después de muchas vueltas, ya se sabe las respuestas de memoria, incluidas las erratas del enunciado. En los exámenes viejos saca 100; en uno nuevo, peor que antes. No estudió más: memorizó.

Ese fenómeno es el **sobreajuste** (*overfitting*), y su diagnóstico ya lo conoces del curso de [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html): se separa un **conjunto de validación** (*validation set*), ejemplos que no se usan para entrenar, y se mira su curva junto a la de entrenamiento. Mientras las dos bajan juntas, la red aprende el patrón. Cuando la de entrenamiento sigue bajando y la de validación se detiene o sube, la red está memorizando.

Las redes lo sufren de una manera particular. La de Paula tiene 13.258 pesos para 200 ejemplos: más de 60 perillas por dígito. Con tanta capacidad, puede acomodarse a cada trazo, a cada mancha del escáner. Y hay un detalle que importa mucho en la oficina: la exactitud casi no cambia mientras la pérdida sube. La red sigue acertando más o menos lo mismo, pero sus errores son cada vez más seguros. Para Simón Arce, el jefe de la oficina, eso es grave: la idea es que la red mande a revisión solo las casillas dudosas, y una red que se equivoca con 99 % de confianza manda ese error directo a la base de datos, sin que nadie lo mire.

La **regularización** (*regularization*) es todo lo que se hace para que la red aprenda el patrón y no los ejemplos. Ninguna técnica es mágica y casi siempre se combinan. Este capítulo recorre las cinco que más se usan.

*Diagrama: **Dónde actúa cada técnica.** Arriba, las cuatro piezas del entrenamiento: datos, red, pérdida y optimizador. Abajo, en cajas punteadas, la técnica que actúa sobre cada una: el aumento de datos cambia los ejemplos que entran; el *dropout* y la normalización cambian lo que pasa dentro de la red; el decaimiento L2 suma un término a la pérdida; la parada temprana mira la validación y decide cuándo dejar de optimizar. En la última línea de cada caja, el efecto que buscan.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html#05-diagrama-1))

## Penalizar los pesos: decaimiento de pesos (L2)

La primera técnica es la más antigua y la conoces de la regresión: ridge. Se le cobra a la red por tener pesos grandes.

> **Imagínalo así.** Piensa en cada peso atado a cero con un elástico. Sin elástico, cada peso se va adonde mejor acomoda los 200 ejemplos, aunque sea lejísimos. Con elástico, solo se aleja de cero el peso que de verdad lo vale. Una red con pesos chicos dibuja funciones más suaves, que no pueden doblarse para pasar por cada ejemplo.

La pérdida que se minimiza pasa a ser la de siempre más una penalización proporcional a la suma de los pesos al cuadrado, la **norma L2** (*L2 norm*):

$$
\text{pérdida} + \frac{\lambda}{2} \sum_j w_j^2
$$

Al derivar, ese término suma $\lambda w$ al gradiente de cada peso, y el paso de SGD queda $w \leftarrow w - \eta(g + \lambda w)$: en cada paso, además de seguir el gradiente, el peso se encoge un poco hacia cero. Por eso se llama **decaimiento de pesos** (*weight decay*). Los sesgos no se suelen penalizar: no hacen que la función se doble. Los detalles de ridge, lasso y por qué se escalan las variables están en el capítulo de regresión de [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html).

Con Adam aparece una sutileza. Si el término $\lambda w$ se suma al gradiente, Adam lo divide por su promedio de gradientes al cuadrado como a todo lo demás, y los pesos con gradientes grandes casi no decaen. En 2017, Ilya Loshchilov y Frank Hutter propusieron separar las dos cosas: Adam con su paso de siempre y, aparte, un encogimiento directo de cada peso. Esa variante es **AdamW**, la del árbol de optimizadores del capítulo 4, y hoy es la manera estándar de usar decaimiento con Adam. En PyTorch: `torch.optim.AdamW(red.parameters(), lr=1e-3, weight_decay=0.01)`; con SGD, el parámetro `weight_decay` de `torch.optim.SGD` hace la versión clásica.

En el laboratorio de la sección siguiente puedes comparar las dos redes. Con el valor que trae el laboratorio, λ ≈ 0,01, la red con decaimiento termina con una pérdida de entrenamiento de 0,175 y de validación de 0,620: la brecha entre las dos curvas baja de 0,636 a 0,444.

### Práctica (en el navegador): El decaimiento L2 en TensorFlow Playground

TensorFlow Playground es una red neuronal que se entrena en el navegador, gratuita y sin registro. Vas a provocar el sobreajuste y frenarlo con L2.

1. Abre [playground.tensorflow.org](https://playground.tensorflow.org/).
2. Elige el conjunto de datos de la espiral (el último de la izquierda). Baja «Ratio of training to test data» a 10 % y sube «Noise» a 50: pocos ejemplos y con ruido.
3. Agrega capas ocultas hasta tener tres, con 8 neuronas cada una. Deja «Regularization» en *None* y pulsa el botón de reproducir. Espera unas 1.000 épocas y anota «Test loss» y «Training loss», arriba a la derecha.
4. Reinicia (botón de la flecha circular), cambia «Regularization» a L2 y «Regularization rate» a 0,003. Entrena de nuevo y anota las dos pérdidas. Repite con 0,03 y con 0,3.

**Qué observar:** sin regularización, la pérdida de entrenamiento baja mucho y la de prueba queda bastante más arriba; la frontera se retuerce para encerrar puntos sueltos. Con L2 chica, la brecha se achica y la frontera se suaviza. Con 0,3, la red casi no aprende: la frontera se vuelve demasiado simple y las dos pérdidas quedan altas. Como el punto de partida es aleatorio, tus cifras serán distintas en cada intento; lo que se repite es la tendencia.

## *Dropout*: apagar neuronas al azar

En 2012, el grupo de Geoffrey Hinton en Toronto propuso una técnica que parecía un sabotaje, y la publicó en detalle en 2014 con Nitish Srivastava como primer autor: en cada paso de entrenamiento, apagar al azar una parte de las neuronas.

> **Imagínalo así.** Un equipo de trabajo donde, cada día, la mitad de las personas falta sin aviso. Nadie puede depender de que un compañero en particular esté: cada uno tiene que saber hacer su parte por sí solo y entender un poco de la de los demás. El equipo se vuelve más robusto. Cuando por fin vienen todos, rinde mejor que un equipo que siempre trabajó completo.

El **dropout** (apagado aleatorio de neuronas) funciona así. En cada minilote, cada neurona oculta se apaga con probabilidad $p$: su salida se pone en cero para ese paso, como si no existiera, y tampoco recibe gradiente. Con $p = 0{,}5$, cada minilote entrena una red distinta con la mitad de las neuronas, elegida al azar. Ninguna neurona puede confiar en que otra específica esté presente, así que no se forman combinaciones frágiles que solo sirven para memorizar ejemplos concretos. Otra manera de verlo: es como entrenar a la vez miles de redes más chicas que comparten pesos, y promediarlas al final.

Al usar la red ya entrenada, en la **inferencia** (*inference*), no se apaga nada. Pero entonces cada neurona recibe, en promedio, el doble de señal que durante el entrenamiento. Para compensarlo, las bibliotecas aplican el **dropout invertido** (*inverted dropout*): durante el entrenamiento, las neuronas que quedan encendidas se multiplican por $1/(1-p)$. Así la suma esperada es la misma en los dos modos, y en la inferencia la red se usa tal cual.

*Diagrama: **Dropout al entrenar y al usar la red.** Tres copias de una red pequeña: cuatro entradas, seis neuronas ocultas y tres salidas. En el minilote 1 se apagan tres neuronas ocultas (círculos punteados con una ×) y sus conexiones se atenúan; las tres que quedan se multiplican por 2. En el minilote 2, el sorteo apaga otras tres. A la derecha, la red en uso: todas las neuronas encendidas, sin sorteo y sin multiplicar. Abajo, la regla de la escala y cómo se activa y desactiva en PyTorch.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html#05-diagrama-2))

En PyTorch, el dropout es una capa: `nn.Dropout(p=0.5)`, puesta después de la activación de una capa oculta. Se enciende y se apaga con el modo de la red: `red.train()` antes de entrenar y `red.eval()` antes de evaluar o servir. Olvidar `red.eval()` es un error clásico: la red sigue apagando neuronas al azar en producción y da respuestas distintas para la misma imagen. Valores típicos: 0,5 en capas densas grandes y entre 0,1 y 0,3 en redes convolucionales o en modelos grandes de texto.

> **Laboratorio interactivo: Entrena con y sin dropout y compara las curvas de entrenamiento y validación**
>
> Dos redes 196-64-10 aprenden de los mismos 200 dígitos, con Adam, durante 40 épocas: la de la izquierda sin regularizar, la de la derecha con dropout. La franja rosa es la brecha entre la pérdida de entrenamiento y la de validación. Abajo, las 64 neuronas ocultas de la red de la derecha: mira cómo cambian las apagadas. Después prueba el decaimiento L2 y los dos juntos.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html#05-lab-1

Con $p = 0{,}5$, la red con dropout termina con pérdida de entrenamiento 0,158 y de validación 0,579, contra 0,014 y 0,649 sin regularizar: la brecha baja de 0,636 a 0,421 y la exactitud de validación sube de 82,2 % a 83,0 %. La red aprende más despacio sus 200 ejemplos y se equivoca con menos seguridad en los demás. Si pruebas los dos juntos, la brecha baja todavía más (0,269), pero la pérdida de validación no mejora (0,632): con tan pocos datos, tanto freno ya le quita a la red capacidad de aprender. La fuerza de cada técnica es un hiperparámetro y se elige mirando la validación.

## Normalización por lotes y por capa

La tercera técnica nació para otro problema y resultó ser también una regularización. En 2015, Sergey Ioffe y Christian Szegedy observaron que, al entrenar, la distribución de las entradas de cada capa cambia todo el tiempo, porque cambian los pesos de las capas anteriores. Cada capa persigue un blanco que se mueve. Lo llamaron **cambio de covariables interno** (*internal covariate shift*) y propusieron fijar ese blanco.

> **Imagínalo así.** Un jurado califica a cantantes que llegan de distintos concursos, cada uno con su escala: uno califica de 1 a 10, otro de 0 a 100, otro de 50 a 60. Antes de comparar, el jurado convierte cada nota a una escala común: cuánto se aleja del promedio de su concurso, medido en desviaciones. Normalizar es eso: que cada número llegue a la siguiente capa en una escala conocida.

La **normalización por lotes** (*batch normalization*, o *batch norm*) toma, para cada neurona, sus sumas ponderadas en todos los ejemplos del minilote, les resta su media y las divide por su desviación estándar. Así, cada neurona entrega valores con media 0 y desviación 1. Como esa escala puede no ser la mejor, después multiplica por un factor $\gamma$ (gamma) y suma un corrimiento $\beta$ (beta), dos números por neurona que la red aprende como cualquier peso:

$$
\hat z = \frac{z - \mu_{\text{lote}}}{\sqrt{\sigma^2_{\text{lote}} + \varepsilon}}
$$

$$
y = \gamma \, \hat z + \beta
$$

El efecto práctico fue enorme: con normalización por lotes se pueden usar tasas de aprendizaje mucho más altas, la red depende menos de la inicialización y se entrenan redes mucho más hondas. Años después, otros investigadores mostraron que la explicación original quizás no era la correcta y que el beneficio viene, sobre todo, de que el paisaje de pérdida se vuelve más suave. La técnica siguió igual de útil. Y regulariza: como la media y la desviación dependen de qué otros ejemplos cayeron en el minilote, cada ejemplo recibe un pequeño ruido distinto en cada época.

Tiene dos complicaciones. Al usar la red ya entrenada no hay minilote, o hay uno de una sola imagen: por eso, durante el entrenamiento se guardan promedios móviles de las medias y desviaciones, y en la inferencia se usan esos. Y con minilotes chicos, las estadísticas del lote son pura casualidad.

La **normalización por capa** (*layer normalization*), de Jimmy Ba, Jamie Kiros y Geoffrey Hinton en 2016, cambia el eje: normaliza cada ejemplo por su cuenta, con todas las neuronas de su capa. No depende del minilote, funciona igual al entrenar y al usar la red, y sirve con secuencias de largo variable. Es la que usan las redes recurrentes modernas y los Transformers, que están en [Modelos de IA](https://aaramirez.github.io/modelos-de-ia/temario.html).

> **Laboratorio interactivo: Normaliza un minilote por columnas y por filas**
>
> La tabla tiene las sumas ponderadas de 5 neuronas para los 6 dígitos de un minilote inventado: cada neurona vive en su propia escala y el 4 llegó con trazo grueso. Normaliza por lotes y mira cómo cada columna queda con media 0; normaliza por capa y mira las filas. Después cambia a un minilote de 2 ejemplos y mueve γ y β.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html#05-lab-4

*Diagrama: **Normalizar dentro de una capa.** A la izquierda, el orden de las operaciones en una capa con normalización: la suma ponderada, la normalización (restar la media y dividir por la desviación), la escala y el corrimiento aprendidos (γ y β, en cajas punteadas porque son la parte de regularización) y la activación. A la derecha, dos tablas de seis dígitos por cinco neuronas: la normalización por lotes promedia una columna (una neurona en todos los ejemplos del minilote) y la normalización por capa promedia una fila (un ejemplo con todas sus neuronas).* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html#05-diagrama-3))

En PyTorch: `nn.BatchNorm1d(64)` después de una capa densa de 64 neuronas, `nn.BatchNorm2d` en las convolucionales del capítulo 6 y `nn.LayerNorm(64)` para la normalización por capa. Igual que el dropout, la normalización por lotes cambia de comportamiento con `red.train()` y `red.eval()`.

## Aumento de datos: rotar, recortar y cambiar el color

Todas las técnicas anteriores frenan a la red. La cuarta ataca el problema por el otro lado: si faltan datos, se fabrican.

> **Imagínalo así.** Para que un niño aprenda a reconocer la letra A, no le muestras mil letras A distintas: le muestras unas pocas, escritas más grande, más chica, un poco torcidas, en la pizarra y en un cuaderno. Sabe que siguen siendo una A. El aumento de datos le enseña lo mismo a la red: qué cambios no cambian la respuesta.

El **aumento de datos** (*data augmentation*) aplica a cada imagen de entrenamiento transformaciones al azar que no cambian su etiqueta, y lo hace de nuevo en cada época. Un 7 rotado diez grados sigue siendo un 7; movido un píxel, también. Con 200 dígitos y 40 épocas, la red ve 8.000 imágenes distintas, nunca dos veces la misma. Las transformaciones dependen del tipo de imagen:

- **Rotar, desplazar y acercar** sirven para casi todo, también para dígitos, siempre en rangos chicos.
- **Recortar** (*random crop*): se toma un pedazo al azar de la imagen y se lleva al tamaño original. Es la más usada con fotos.
- **Voltear horizontalmente** (*horizontal flip*) sirve con fotos de gatos o de autos, que siguen siendo gatos y autos en el espejo. Con dígitos es un error: un 2 o un 7 al revés no aparece en ningún formulario.
- **Cambiar el color** (*color jitter*): brillo, contraste, saturación y tono al azar, para fotos tomadas con distinta luz. Los dígitos de la muestra son grises, así que aquí lo más parecido sería cambiar el grosor del trazo o el contraste de la tinta.

La regla de fondo: cada transformación codifica algo que sabes del problema. Elegirlas es poner en la red ese conocimiento, y elegir mal le enseña algo falso.

> **Laboratorio interactivo: Aumento de datos: elige transformaciones y mira los dígitos nuevos que genera**
>
> Mueve la rotación, el desplazamiento, el acercamiento y el ruido, y mira las 12 variantes del mismo dígito. Con «Otro dígito» cambias de ejemplo. Después pulsa «Entrenar sin aumento y con aumento»: dos redes aprenden de los mismos 200 dígitos durante 40 épocas, una con las imágenes originales y otra con tus transformaciones. Prueba también el volteo.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html#05-lab-2

Con las transformaciones que trae el laboratorio (rotación de hasta 10°, desplazamiento de hasta medio píxel de la imagen de 14 × 14 y acercamiento de hasta 10 %), la mejor pérdida de validación baja de 0,573 sin aumento a 0,514 con aumento, y la exactitud en ese punto sube de 82,2 % a 84,6 %. Si además se agrega el volteo horizontal, la mejor pérdida empeora a 0,701 y la exactitud cae a 77,8 %: la red pierde tiempo aprendiendo dígitos que no existen.

En los datos completos la ganancia suele ser mayor. En 2003, Patrice Simard y sus colegas de Microsoft Research llevaron el error en MNIST a 0,4 % agregando a una red convolucional **distorsiones elásticas** (*elastic distortions*): deformaciones suaves que imitan cómo tiembla la mano al escribir. En PyTorch, las transformaciones están en `torchvision.transforms.v2`: `RandomRotation(10)`, `RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))`, `RandomResizedCrop`, `ColorJitter`, `RandomHorizontalFlip` y `ElasticTransform`, entre otras. Se aplican al cargar cada imagen, solo en el conjunto de entrenamiento, nunca en el de validación ni en el de prueba. Las técnicas de aumento más avanzadas para imágenes están en [Visión por computador](https://aaramirez.github.io/vision-por-computador/temario.html).

> **Un caso real.** En 2012, AlexNet ganó el concurso de clasificación de ImageNet con una ventaja que sorprendió a todos: una red convolucional con unos 60 millones de pesos, entrenada con 1,2 millones de fotos de 1.000 clases. Es mucha foto, pero también son muchísimos pesos, y sus autores (Alex Krizhevsky, Ilya Sutskever y Geoffrey Hinton) escribieron que sin regularización la red sobreajustaba de manera notable. Usaron dos técnicas de este capítulo. Aumento de datos: recortes al azar de 224 × 224 píxeles dentro de cada imagen de 256 × 256, sus reflejos horizontales y pequeños cambios de color, lo que multiplicaba el conjunto de entrenamiento por más de 2.000. Y dropout con $p = 0{,}5$ en las dos primeras capas densas, que según el artículo duplicaba el tiempo necesario para converger pero evitaba el sobreajuste. Las dos siguen siendo estándar.

## Parada temprana

La quinta técnica es la más simple y casi siempre está: dejar de entrenar cuando la validación deja de mejorar.

> **Imagínalo así.** Cuando horneas pan, no pones el temporizador en una hora y te vas. Miras por el vidrio cada pocos minutos, y cuando está dorado lo sacas. Si esperas de más, se quema; si lo sacas antes, queda crudo. La parada temprana es mirar por el vidrio: la curva de validación dice cuándo está listo.

La **parada temprana** (*early stopping*) funciona así. Después de cada época se mide la pérdida de validación. Si es la mejor hasta ahora, se guardan los pesos en un **punto de control** (*checkpoint*). Si pasan varias épocas seguidas sin mejorar, se detiene el entrenamiento y se recuperan los pesos guardados. El número de épocas que se espera es la **paciencia** (*patience*): poca paciencia para en el primer tropiezo de una curva con ruido; mucha desperdicia tiempo.

Es una regularización porque limita cuánto se alejan los pesos de su punto de partida: cada época de más es más libertad para memorizar. Y tiene una ventaja que las demás no tienen: además de mejorar el modelo, ahorra cómputo.

> **Laboratorio interactivo: Parada temprana: detén el entrenamiento en el mejor punto de validación**
>
> Una red 196-64-10 sin regularizar entrena con 200 dígitos durante 60 épocas. Mueve la paciencia: la línea punteada marca dónde pararía y el punto verde, la época cuyos pesos se recuperan. Compara la exactitud en prueba de esa época con la que tendría si hubiera seguido hasta el final. Cambia a vigilar la exactitud y prueba otra semilla.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html#05-lab-3

Con paciencia 5, la red para en la época 19 y recupera los pesos de la época 14. En prueba, esos pesos aciertan el 83,0 %; si hubiera seguido las 60 épocas, el 83,4 %. Casi lo mismo. La diferencia está en la pérdida: 0,573 en la época restaurada contra 0,710 al final. La red de la época 60 se equivoca casi igual de seguido, pero con mucha más seguridad, y para la oficina eso pesa: con el modelo de la época 14, más errores caen debajo del umbral de confianza y van a revisión. De paso, se ahorran 41 de las 60 épocas.

Dos cuidados. Primero, la parada la decide la validación, nunca la prueba; si eligieras la época mirando la prueba, la prueba dejaría de ser una medida honesta. Segundo, conviene vigilar la pérdida antes que la exactitud: con 500 dígitos, la exactitud cambia a saltos de 0,2 % y no ve la confianza. En Keras, la parada temprana es `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`; en PyTorch se escribe a mano en el ciclo de entrenamiento con `torch.save(red.state_dict(), "mejor.pt")`, o con bibliotecas como PyTorch Lightning.

### Práctica (en la terminal): Cuatro remedios para una red que memoriza

Vas a entrenar una red 784-256-10 con solo 1.000 dígitos de MNIST, a propósito, y a compararla con cuatro remedios: decaimiento L2, dropout, aumento de datos y parada temprana. Usa la carpeta `digitos` del capítulo 1.

1. Entra a la carpeta y activa el entorno:

```
# Windows
cd $HOME\digitos
.venv\Scripts\activate

# macOS y Linux
cd ~/digitos
source .venv/bin/activate
```

2. Guarda este programa como `regularizar.py`:

```
"""Con solo 1.000 dígitos, una red 784-256-10 memoriza. Cuatro remedios: decaimiento L2, dropout,
aumento de datos (mover la imagen hasta 2 píxeles) y parada temprana."""
import numpy as np

d = np.load("datos/mnist.npz")
X = d["x_train"].reshape(-1, 784) / 255.0
y = d["y_train"]
X_ent, y_ent = X[:1000], y[:1000]                    # pocos datos, a propósito
X_val, y_val = X[50000:55000], y[50000:55000]        # validación: 5.000 que no se usan para entrenar
X_pru = d["x_test"].reshape(-1, 784) / 255.0         # prueba: se mira una vez, al final
y_pru = d["y_test"]
EPOCAS, LOTE, TASA = 60, 32, 0.001

def adelante(P, X, p_drop=0.0, rng=None):
    W1, b1, W2, b2 = P
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    mascara = None
    if p_drop > 0:                                   # dropout invertido: apaga y escala las que quedan
        mascara = (rng.random(a1.shape) >= p_drop) / (1 - p_drop)
        a1 = a1 * mascara
    z2 = a1 @ W2 + b2
    z2 -= z2.max(axis=1, keepdims=True)
    p = np.exp(z2); p /= p.sum(axis=1, keepdims=True)
    return z1, a1, mascara, p

def medir(P, X, y):
    p = adelante(P, X)[3]
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean(), (p.argmax(1) == y).mean()

def mover(Xb, rng, maximo=2):
    """Aumento de datos: cada imagen se corre al azar hasta 2 píxeles en cada eje."""
    img = Xb.reshape(-1, 28, 28).copy()
    for k in range(len(img)):
        dx, dy = rng.integers(-maximo, maximo + 1, 2)
        img[k] = np.roll(np.roll(img[k], dy, axis=0), dx, axis=1)
    return img.reshape(-1, 784)

def entrenar(p_drop=0.0, l2=0.0, aumento=False, semilla=42):
    rng = np.random.default_rng(semilla)
    P = [rng.normal(0, np.sqrt(2 / 784), (784, 256)), np.zeros(256),
         rng.normal(0, np.sqrt(2 / 256), (256, 10)), np.zeros(10)]
    m = [np.zeros_like(p) for p in P]; s = [np.zeros_like(p) for p in P]; t = 0
    hist, mejor = [], (np.inf, 0, None)
    for epoca in range(1, EPOCAS + 1):
        orden = rng.permutation(len(X_ent))
        for k in range(0, len(orden), LOTE):
            idx = orden[k:k + LOTE]
            Xb, yb = X_ent[idx], y_ent[idx]
            if aumento:
                Xb = mover(Xb, rng)
            z1, a1, mascara, p = adelante(P, Xb, p_drop, rng)
            dz2 = p.copy(); dz2[np.arange(len(yb)), yb] -= 1; dz2 /= len(yb)
            da1 = dz2 @ P[2].T
            if mascara is not None:
                da1 *= mascara
            dz1 = da1 * (z1 > 0)
            G = [Xb.T @ dz1, dz1.sum(0), a1.T @ dz2, dz2.sum(0)]
            G[0] += l2 * P[0]; G[2] += l2 * P[2]      # decaimiento L2: empuja cada peso hacia cero
            t += 1
            for p_, g, m_, s_ in zip(P, G, m, s):    # Adam
                m_ *= 0.9; m_ += 0.1 * g
                s_ *= 0.999; s_ += 0.001 * g * g
                p_ -= TASA * (m_ / (1 - 0.9 ** t)) / (np.sqrt(s_ / (1 - 0.999 ** t)) + 1e-8)
        pe, ae = medir(P, X_ent, y_ent)
        pv, av = medir(P, X_val, y_val)
        hist.append((pe, pv, av))
        if pv < mejor[0]:
            mejor = (pv, epoca, [p_.copy() for p_ in P])   # parada temprana: guarda los mejores pesos
    return P, hist, mejor

print(f"{'Modelo':<22}{'pérdida ent.':>13}{'pérdida val.':>13}{'mejor val. (época)':>21}{'exactitud val.':>16}")
for nombre, kw in [("Sin regularizar", {}), ("Decaimiento L2 0,001", {"l2": 1e-3}),
                   ("Dropout 0,5", {"p_drop": 0.5}), ("Aumento ±2 px", {"aumento": True})]:
    P, hist, mejor = entrenar(**kw)
    pe, pv, av = hist[-1]
    print(f"{nombre:<22}{pe:>13.3f}{pv:>13.3f}{mejor[0]:>14.3f} ({mejor[1]:>2}){av:>16.2%}")
    if nombre == "Sin regularizar":
        base_final, base_mejor = P, mejor

print("\nParada temprana sobre la red sin regularizar (la prueba se mira solo ahora):")
print(f"   pesos de la época 60: exactitud en prueba {medir(base_final, X_pru, y_pru)[1]:.2%}, pérdida {medir(base_final, X_pru, y_pru)[0]:.3f}")
print(f"   pesos de la época {base_mejor[1]}: exactitud en prueba {medir(base_mejor[2], X_pru, y_pru)[1]:.2%}, pérdida {medir(base_mejor[2], X_pru, y_pru)[0]:.3f}")
```

3. Córrelo (tarda unos minutos):

```
# Windows
python regularizar.py

# macOS y Linux
python3 regularizar.py
```

**Qué observar:** sin regularizar, la pérdida de entrenamiento llega a 0,001 y la de validación a 0,479, después de tocar su mínimo (0,392) en la época 10: memorizó. El decaimiento L2 y el dropout bajan la pérdida de validación final (0,399 y 0,442) y apenas mueven la exactitud (88,70 % y 89,22 %, contra 88,86 %). El aumento de datos es el que más rinde: la pérdida de validación queda en 0,214 y la exactitud sube a 93,24 %, porque cada época la red ve 1.000 imágenes que no había visto. En la parada temprana, los pesos de la época 10 aciertan el 88,76 % en prueba, casi lo mismo que los de la época 60 (89,07 %), pero con una pérdida mucho menor (0,371 contra 0,464): errores menos seguros de sí mismos. Las cifras pueden variar un poco con otra versión de numpy.

## Sesgo y varianza en redes: el resumen está en Aprendizaje automático

Todo este capítulo es una aplicación del dilema entre **sesgo** (*bias*), el error de un modelo demasiado simple, y **varianza** (*variance*), el error de un modelo que cambia mucho con cada muestra de datos. El curso de [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html) lo explica con curvas de validación y de aprendizaje, y esas herramientas sirven igual con redes: si la red no aprende ni los datos de entrenamiento, le falta capacidad (más neuronas, más capas, menos regularización); si los aprende y falla en validación, le sobra libertad (más datos, aumento, regularización).

Las redes grandes, sin embargo, agregaron un giro que la teoría clásica no anticipaba. Según la curva en forma de U, al agrandar un modelo el error de prueba primero baja y después sube, porque el modelo empieza a memorizar. En 2019, Mikhail Belkin y sus colegas, y luego un equipo de OpenAI encabezado por Preetum Nakkiran, mostraron que si se sigue agrandando, el error vuelve a bajar. El pico aparece cerca del **umbral de interpolación** (*interpolation threshold*), el tamaño en que el modelo apenas alcanza a ajustar exactamente todos los ejemplos de entrenamiento; más allá, entre las muchas maneras de ajustarlos, el entrenamiento con descenso por gradiente tiende a encontrar soluciones suaves que generalizan bien. El fenómeno se llama **doble descenso** (*double descent*) y ayuda a entender por qué modelos con muchísimos más pesos que ejemplos funcionan.

*Diagrama: **La U clásica y el doble descenso.** El eje horizontal es el tamaño del modelo y el vertical, el error. La curva discontinua azul es el error de entrenamiento: baja hasta casi cero. La curva sólida roja es el error de prueba. A la izquierda de la línea punteada, la zona clásica: el error de prueba forma la U de sesgo y varianza. En la línea punteada, el umbral de interpolación, el error de prueba tiene un pico. A la derecha, en la zona de las redes grandes, vuelve a bajar. Es un dibujo esquemático, no una medición.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/05-regularizacion.html#05-diagrama-4))

Eso no hace inútil la regularización: el pico existe, la posición de una red concreta en la curva no siempre se conoce, y en el régimen de pocos datos, el de los formularios propios de Rosa, el sobreajuste es tan real como en el laboratorio. Lo que cambia es la receta: en la práctica moderna se prefiere una red algo más grande que lo justo, bien regularizada, antes que una red apenas suficiente.

> **En la práctica.** **La receta de regularización de Paula.** Para la red de dígitos, Paula agrega a su receta del capítulo 4 cuatro piezas: aumento de datos con rotaciones de hasta 10° y desplazamientos de hasta 2 píxeles (sin volteos), dropout de 0,2 en la capa oculta, decaimiento con AdamW y parada temprana con paciencia 5 sobre la pérdida de validación. Le explica a Simón por qué le importa la pérdida y no solo la exactitud: la oficina va a decidir qué casillas revisa la gente según la confianza de la red, y una red sobreajustada da confianza alta incluso cuando se equivoca. Bruno pregunta si el aumento de datos hace más lento el servicio. No: las transformaciones solo se aplican al entrenar. El siguiente paso es cambiar la forma de la red: una red densa trata cada píxel por separado y no sabe que un trazo movido un píxel sigue siendo el mismo trazo. El capítulo 6 le da a la red ese conocimiento con convoluciones.

## La idea clave

Una red con miles de pesos y pocos ejemplos memoriza, y se nota en las curvas: la de entrenamiento sigue bajando y la de validación se detiene o sube, aunque la exactitud casi no cambie. Regularizar es ponerle límites para que aprenda el patrón. El decaimiento L2 cobra por los pesos grandes; el dropout apaga neuronas al azar para que ninguna dependa de otra; la normalización estabiliza la escala de cada capa y agrega un poco de ruido; el aumento de datos fabrica ejemplos nuevos que enseñan qué cambios no cambian la respuesta; la parada temprana deja de entrenar en el mejor punto de validación. Se combinan, su fuerza se elige con la validación, y la prueba se mira una sola vez, al final.

## Pruébate

### Pruébate

- **La pérdida de entrenamiento de tu red sigue bajando y la de validación empezó a subir, pero la exactitud de validación casi no cambia. ¿Qué está pasando?**
  Respuesta: La red está memorizando: sus aciertos son casi los mismos, pero sus errores son cada vez más seguros, y eso sube la pérdida. Es sobreajuste aunque la exactitud no lo muestre.
- **¿Por qué con Adam se prefiere AdamW en vez de sumar λw al gradiente?**
  Respuesta: Porque Adam divide el gradiente por su promedio de gradientes al cuadrado, y así los pesos con gradientes grandes casi no decaen. AdamW aplica el decaimiento aparte, directo sobre cada peso.
- **¿Por qué, durante el entrenamiento con dropout de p = 0,5, las neuronas que quedan encendidas se multiplican por 2?**
  Respuesta: Para que la suma que recibe la capa siguiente valga, en promedio, lo mismo que en la inferencia, cuando están todas encendidas y no se multiplica nada (dropout invertido).
- **¿Qué diferencia hay entre normalizar por lotes y por capa, y cuál conviene con minilotes de 2 ejemplos?**
  Respuesta: Por lotes normaliza cada neurona con las estadísticas de los ejemplos del minilote; por capa normaliza cada ejemplo con todas sus neuronas. Con minilotes de 2 conviene por capa, porque no depende del minilote.
- **¿Por qué voltear horizontalmente sirve para fotos de gatos y no para dígitos?**
  Respuesta: Porque un gato en el espejo sigue siendo un gato, pero un 2 o un 7 en el espejo no es un dígito que aparezca en un formulario: el volteo le enseñaría a la red algo falso.
- **¿Por qué la parada temprana debe decidirse con la validación y no con la prueba?**
  Respuesta: Porque si se elige la época mirando la prueba, la prueba pasa a ser parte del ajuste y deja de medir honestamente cómo le irá a la red con datos nuevos.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es el suavizado de etiquetas (*label smoothing*) y por qué se considera una regularización?
   Pista: busca «label smoothing Szegedy 2016».
2. ¿Qué son mixup, Cutout y CutMix, y en qué se diferencian del aumento de datos clásico?
   Pista: busca los tres nombres junto con «data augmentation».
3. ¿Qué son la normalización por grupos (*group normalization*) y RMSNorm, y por qué aparecieron después de la normalización por lotes y por capa?
4. ¿Qué es el *dropout* de Monte Carlo y cómo se usa para estimar la incertidumbre de una predicción?
   Pista: busca «Monte Carlo dropout Gal Ghahramani».
5. ¿Qué dice la «hipótesis del billete de lotería» (*lottery ticket hypothesis*) sobre las redes grandes?
   Pista: busca «Frankle Carbin 2019».

## Para saber más

### Para saber más

- [Deep Learning, capítulo 7: regularización](https://www.deeplearningbook.org/contents/regularization.html) · Goodfellow, Bengio y Courville: decaimiento de pesos, aumento de datos, parada temprana y dropout, con la matemática completa, en inglés
- [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) · el artículo de Srivastava, Hinton y otros, en inglés
- [Batch Normalization](https://arxiv.org/abs/1502.03167) · el artículo original de Ioffe y Szegedy, en inglés
- [Transforming and augmenting images](https://docs.pytorch.org/vision/stable/transforms.html) · la documentación oficial de las transformaciones de torchvision, en inglés
