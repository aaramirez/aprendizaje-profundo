---
titulo: "Redes recurrentes y secuencias"
curso: "Aprendizaje profundo"
posicion: "Capítulo 07 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/07-redes-recurrentes.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Redes recurrentes y secuencias

*Un texto, una grabación o una serie de números diarios no se entienden pieza por pieza: importa el orden. Una red recurrente lee una secuencia paso a paso con el mismo bloque y lleva un estado que funciona como memoria. Este capítulo muestra por qué esa memoria se desvanece, cómo la arreglaron las LSTM con sus compuertas y por qué, aun así, las recurrentes dejaron paso a la atención.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/07-redes-recurrentes.html.

## Datos en secuencia: el orden importa

La red convolucional ya lee las casillas sueltas, y Simón Arce quiere el paso siguiente. «Las casillas no viven solas», le dijo a Paula. «Una fecha tiene día, mes y año, y el día no puede ser 45. El monto se escribe dos veces, en números y en letras, y las dos tienen que coincidir. ¿Puede la red leer el campo entero?». Rosa Duarte agregó su experiencia: cuando un dígito está borroso, ella mira los de al lado. En una fecha, un dígito dudoso después de «3» es casi seguro un 0 o un 1.

Hasta aquí, cada red del curso recibe una entrada de tamaño fijo (196 píxeles) y devuelve una respuesta. Muchos datos no son así. Son una **secuencia** (*sequence*): una serie de elementos donde el orden lleva información.

- **Texto**: «el perro mordió al cartero» y «el cartero mordió al perro» tienen las mismas palabras.
- **Audio**: una grabación es una serie de miles de muestras por segundo; el sonido de una sílaba depende de las anteriores.
- **Series de tiempo** (*time series*): los formularios que llegan cada día a la oficina, el consumo eléctrico de cada hora, la cotización de cada minuto.
- **Campos de un formulario**: los caracteres de un número de documento, de una fecha o de un monto, uno detrás de otro.

Las secuencias tienen además largos distintos: una fecha tiene 8 caracteres y una dirección, 40. Una red densa necesita un número fijo de entradas y tendría que aprender por separado qué significa una coma en la posición 5 y en la 12.

> **Imagínalo así.** Cuando lees una novela no guardas cada palabra: llevas en la cabeza un resumen de lo que pasó hasta ahora, y cada frase nueva lo actualiza. Si en el capítulo 3 alguien guardó una llave en un cajón, esa información viaja contigo hasta el capítulo 20, donde importa. Una red recurrente hace lo mismo: lee un elemento por vez y actualiza un resumen que lleva consigo.

## La red recurrente: el mismo bloque aplicado en cada paso

Una **red neuronal recurrente** (*recurrent neural network*, RNN) procesa la secuencia de a un elemento por vez. En cada paso $t$ recibe la entrada $x_t$ (un carácter, una fila de píxeles, el dato de un día) y su propio **estado oculto** (*hidden state*) del paso anterior, $h_{t-1}$, un vector de números que hace de memoria. Con los dos calcula el estado nuevo:

$$
h_t = \tanh(W h_{t-1} + U x_t + b)
$$

$U$ son los pesos que miran la entrada, $W$ los que miran la memoria y $b$ un sesgo. La activación es la **tangente hiperbólica** (*tanh*) del capítulo 1, que deja cada número del estado entre −1 y 1. Si hace falta una salida en ese paso, sale del estado con otra capa: $y_t = V h_t$. El primer estado, $h_0$, suele ser un vector de ceros.

Lo importante es lo que no cambia: $W$, $U$, $b$ y $V$ son **los mismos en todos los pasos**. La red es un solo bloque que se aplica una y otra vez, y que se pasa el estado a sí mismo. Por eso se dibuja con un lazo. Es la misma idea de la convolución, llevada al tiempo: la CNN usa el mismo filtro en cada posición de la imagen; la RNN usa el mismo bloque en cada paso de la secuencia. Con eso acepta secuencias de cualquier largo con un número fijo de pesos.

*Diagrama: **Una red recurrente plegada y desplegada en el tiempo.** A la izquierda, el bloque con su lazo: recibe la entrada x (naranja), calcula el estado h (morado) y se lo devuelve a sí mismo por la flecha W; la salida y (rosa) sale por V. A la derecha, el mismo bloque desplegado para la secuencia «3 5 , 5»: cuatro copias, una por carácter, que se pasan el estado de izquierda a derecha. Las etiquetas U, W y V se repiten: son las mismas matrices en todos los pasos.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/07-redes-recurrentes.html#07-diagrama-1))

Según dónde se piden salidas, la misma red resuelve tareas distintas:

- **Muchos a uno** (*many-to-one*): se lee toda la secuencia y se usa solo el último estado. Por ejemplo, decidir si un campo de fecha es válido, o clasificar el sentimiento de una reseña.
- **Muchos a muchos** (*many-to-many*): una salida por paso, como marcar cada carácter de un campo como dígito, separador o letra, o predecir el carácter siguiente.
- **Uno a muchos** (*one-to-many*): una entrada y una secuencia de salida, como escribir una descripción a partir de una foto.

Una RNN también puede leer una imagen. Si cada fila de un dígito de 28 × 28 se toma como un paso, la imagen se vuelve una secuencia de 28 vectores de 28 píxeles, de arriba abajo. La red ve el trazo aparecer fila por fila, como alguien que lee el dígito con una tarjeta que va bajando, y al final decide con su último estado.

### Práctica (en la terminal): Una red recurrente escrita a mano que lee cada dígito fila por fila

Vas a programar con numpy una RNN de 64 neuronas de estado, con su pase hacia adelante y su retropropagación en el tiempo, y a entrenarla tres épocas con los 60.000 dígitos de MNIST. Entra a `digitos` y activa el entorno (los mismos `cd` y `activate` del capítulo 1); solo hace falta numpy.

1. Guarda este programa como `recurrente.py` dentro de `digitos`:

```
"""Capítulo 07: una red recurrente simple, escrita con numpy, que lee cada dígito fila por fila (28 pasos)."""
import time

import numpy as np

rng = np.random.default_rng(42)
d = np.load("datos/mnist.npz")
x_ent, y_ent = d["x_train"].astype(np.float32) / 255, d["y_train"]
x_pru, y_pru = d["x_test"].astype(np.float32) / 255, d["y_test"]
H, T = 64, 28                                         # 64 neuronas de estado, 28 filas = 28 pasos
U = rng.normal(0, np.sqrt(1 / 28), (28, H)).astype(np.float32)   # entrada -> estado
W = (np.eye(H) * 0.9).astype(np.float32)                          # estado -> estado (el lazo)
b = np.zeros(H, np.float32)
V = rng.normal(0, np.sqrt(1 / H), (H, 10)).astype(np.float32)    # último estado -> 10 dígitos
c = np.zeros(10, np.float32)

def adelante(x):
    """x: (lote, 28, 28). Devuelve los estados h_0..h_28 y las probabilidades."""
    h = [np.zeros((x.shape[0], H), np.float32)]
    for t in range(T):                                # el MISMO U, W y b en cada paso
        h.append(np.tanh(x[:, t] @ U + h[-1] @ W + b))
    z = h[-1] @ V + c
    p = np.exp(z - z.max(1, keepdims=True))
    return h, p / p.sum(1, keepdims=True)

def exactitud(x, y):
    return np.mean([(adelante(x[i:i + 2000])[1].argmax(1) == y[i:i + 2000]).mean() for i in range(0, len(x), 2000)])

lr = 0.05
for epoca in range(1, 4):
    t0 = time.time()
    orden = rng.permutation(60000)
    for i in range(0, 60000, 64):
        lote = orden[i:i + 64]
        x, y = x_ent[lote], y_ent[lote]
        h, p = adelante(x)
        dz = p.copy()
        dz[np.arange(len(y)), y] -= 1
        dz /= len(y)
        gV, gc = h[-1].T @ dz, dz.sum(0)
        dh = dz @ V.T
        gU, gW, gb = np.zeros_like(U), np.zeros_like(W), np.zeros_like(b)
        for t in range(T, 0, -1):                     # retropropagación en el tiempo
            da = dh * (1 - h[t] ** 2)                 # derivada de tanh
            gU += x[:, t - 1].T @ da
            gW += h[t - 1].T @ da
            gb += da.sum(0)
            dh = da @ W.T                             # el gradiente pasa al paso anterior
        for g in (gU, gW, gb, gV, gc):                # recorte del gradiente
            n = np.linalg.norm(g)
            if n > 1:
                g *= 1 / n
        for w, g in ((U, gU), (W, gW), (b, gb), (V, gV), (c, gc)):
            w -= lr * g                               # descenso por gradiente
    print(f"época {epoca}: prueba {exactitud(x_pru, y_pru):.2%} ({time.time() - t0:.0f} s)")

print(f"Pesos: {U.size + W.size + b.size + V.size + c.size:,}".replace(",", "."))
```

2. Córrelo (tarda menos de un minuto):

```
# Windows
python recurrente.py

# macOS y Linux
python3 recurrente.py
```

3. Busca en el código las dos líneas que hacen recurrente a la red: la del pase hacia adelante que usa `h[-1]` y la del pase hacia atrás que calcula `dh = da @ W.T`.

**Qué observar:** la red llega al 87,5 % en la primera época, al 93,5 % en la segunda y al 94,9 % en la tercera, con 6.602 pesos, aunque nunca ve la imagen entera de una vez: solo una fila por paso y lo que guardó en su estado. Los gradientes `gU`, `gW` y `gb` se **suman** en los 28 pasos, porque los mismos pesos se usaron 28 veces. La red convolucional del capítulo 6 llega más alto, porque una imagen no es una secuencia natural; la recurrente brilla donde el orden es el dato. Las cifras pueden variar en el último decimal con otra versión de numpy.

## Retropropagación en el tiempo

¿Cómo se entrena un bloque que se usa muchas veces? Con el mismo truco del dibujo: se **despliega** (*unroll*) la red en el tiempo. Una secuencia de 28 pasos se convierte en una red de 28 capas, una por paso, que comparten los mismos pesos. Esa red desplegada es un grafo de cómputo como los del capítulo 3, y se le aplica la retropropagación de siempre. A esa aplicación se le llama **retropropagación en el tiempo** (*backpropagation through time*, BPTT).

> **Imagínalo así.** Imagina una carrera de postas donde los cuatro corredores son la misma persona, que vuelve a la largada después de cada vuelta. Si el equipo llegó tarde, para saber cuánto culpar a esa persona hay que sumar lo que perdió en cada una de las cuatro vueltas. Con un peso compartido pasa igual: su gradiente total es la suma de los gradientes de cada paso donde se usó.

Hay dos diferencias con una red común. La primera: como $W$ y $U$ se usan en todos los pasos, su gradiente es la **suma** de las contribuciones de cada paso. La segunda: para llegar al paso $t$ desde el final, el gradiente atraviesa todos los pasos intermedios, y en cada uno se multiplica por $W$ y por la derivada de tanh. Esa cadena de multiplicaciones es la que trae problemas en la sección siguiente.

BPTT tiene también un costo práctico: para el pase hacia atrás hay que guardar el estado de cada paso, y con secuencias de miles de pasos la memoria no alcanza. La solución habitual es la **retropropagación truncada** (*truncated BPTT*): se corta la secuencia en tramos de, por ejemplo, 100 pasos; el estado sí pasa de un tramo al siguiente, pero el gradiente solo viaja hacia atrás dentro de cada tramo. Es una aproximación: la red puede usar memoria más larga, pero no recibe señal para aprenderla.

La otra limitación es de velocidad: el paso 10 necesita el estado del paso 9, así que los pasos no se pueden calcular a la vez, y una tarjeta gráfica, que gana velocidad con miles de cuentas en paralelo, queda subutilizada.

## La memoria que se desvanece

Volvamos a la cadena de multiplicaciones. Para saber cuánto influyó en el último estado lo que la red leyó hace $k$ pasos, el gradiente tiene que atravesar $k$ veces el bloque. En cada paso se multiplica por $W$ y por la derivada de tanh, que nunca pasa de 1 y suele ser bastante menor. Si ese factor vale, en promedio, 0,6, después de 20 pasos queda $0{,}6^{20} \approx 0{,}00004$.

> **Imagínalo así.** Es el juego del teléfono descompuesto. Una frase pasa de oreja en oreja, y cada persona entiende un poco menos. Con tres personas, el mensaje llega casi entero; con veinte, no queda nada del original. Una RNN simple es una fila de veinte personas que, encima, son todas iguales: si cada una pierde el 40 % en el camino, la pérdida se compone.

Es el **gradiente que se desvanece** (*vanishing gradient*) del capítulo 3, ahora en el tiempo: la red desplegada es muy profunda aunque tenga una sola capa. Si el factor es mayor que 1, pasa lo contrario: el gradiente crece paso a paso y **explota** (*exploding gradient*), y un solo minilote puede mandar los pesos a cualquier parte. Sepp Hochreiter lo analizó en su tesis de 1991, y Yoshua Bengio, Patrice Simard y Paolo Frasconi lo publicaron en 1994.

La explosión tiene un arreglo sencillo: el **recorte del gradiente** (*gradient clipping*). Si la norma del gradiente pasa de un límite, se lo achica hasta ese límite sin cambiarle la dirección. La práctica anterior lo hace en cuatro líneas. El desvanecimiento es más difícil, porque no hay nada que recortar: la señal simplemente no llega. Y su consecuencia es grave. La red aprende con facilidad lo que depende de los últimos pasos y casi no puede aprender lo que depende de algo lejano. Para el monto en letras de Simón, eso significa que, al llegar a «… y cinco centavos», la red ya olvidó si empezó con «mil» o con «cien».

*Diagrama: **Retropropagación en el tiempo en una red simple y en una LSTM.** Arriba, la red simple: el pase hacia adelante va de izquierda a derecha hasta la pérdida (rosa), y el gradiente (ámbar, punteado) vuelve de derecha a izquierda. En cada paso se multiplica por 0,6 y la flecha se adelgaza: 1, 0,6, 0,36, 0,22, 0,13, 0,08. Abajo, la LSTM: el gradiente viaja por la línea de la celda y en cada paso solo se multiplica por la compuerta de olvido, cercana a 0,98, y casi no se adelgaza. Las cuentas al pie dan el resultado a 20 pasos.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/07-redes-recurrentes.html#07-diagrama-2))

> **Laboratorio interactivo: La memoria que se desvanece: cuánto recuerda una red recurrente simple y una LSTM de lo que vio hace 5, 20 y 50 pasos**
>
> Dos redes de 16 neuronas leen las mismas secuencias de 60 pasos de ruido. La curva mide, con retropropagación en el tiempo de verdad, cuánto cambia el último estado si cambia lo que la red leyó hace k pasos. Empieza con los valores iniciales y mira las tarjetas de 5, 20 y 50 pasos. Después sube el sesgo de la compuerta de olvido de la LSTM, y por último lleva la escala de la red simple por encima de 1.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/07-redes-recurrentes.html#07-lab-1

En el laboratorio se ven tres cosas. La red simple, con su escala por debajo de 1, recuerda lo de hace 5 pasos y olvida lo de hace 20: su curva cae en línea recta en la escala logarítmica, que es la firma de una multiplicación repetida. Si la escala pasa de 1, la curva deja de caer y hasta sube: es el gradiente que explota, y la red se vuelve inestable. Y la LSTM con su compuerta de olvido cerrada olvida igual que la red simple; con la compuerta abierta, la curva se aplana y la señal de hace 50 pasos sigue viva. La arquitectura sola no basta: importa que la compuerta empiece abierta.

### Práctica (en la terminal): El gradiente que llega desde 5, 20 y 50 pasos atrás, medido con PyTorch

Vas a pedirle a PyTorch que haga la retropropagación en el tiempo por ti y a medir cuánto gradiente llega a cada paso de una secuencia de 60, en una red simple y en dos LSTM. Necesitas PyTorch, instalado en la práctica del capítulo 6. Entra a `digitos` y activa el entorno.

1. Guarda este programa como `memoria.py`:

```
"""Capítulo 07: cuánto influye en el último estado lo que la red leyó hace k pasos.
Mide el gradiente del último estado con respecto a cada entrada (retropropagación en el tiempo, con autograd)."""
import torch
from torch import nn

torch.manual_seed(42)
x = (torch.randn(200, 60, 1) * 0.5).requires_grad_(True)   # 200 secuencias de 60 pasos de ruido

redes = {
    "red simple (tanh)": nn.RNN(1, 32, batch_first=True),
    "LSTM, sesgo de olvido 0": nn.LSTM(1, 32, batch_first=True),
    "LSTM, sesgo de olvido 3": nn.LSTM(1, 32, batch_first=True),
}
with torch.no_grad():                           # PyTorch ordena las compuertas: entrada, olvido, candidato, salida
    redes["LSTM, sesgo de olvido 0"].bias_ih_l0[32:64] = 0.0
    redes["LSTM, sesgo de olvido 0"].bias_hh_l0[32:64] = 0.0
    redes["LSTM, sesgo de olvido 3"].bias_ih_l0[32:64] = 3.0
    redes["LSTM, sesgo de olvido 3"].bias_hh_l0[32:64] = 0.0

print(f"{'':26}{'hace 1':>10}{'hace 5':>10}{'hace 20':>10}{'hace 50':>10}")
for nombre, red in redes.items():
    x.grad = None
    estados, _ = red(x)
    estados[:, -1].sum().backward()             # el gradiente viaja hacia atrás por los 60 pasos
    g = x.grad.abs().mean(0)[:, 0]              # tamaño promedio del gradiente en cada paso
    print(f"{nombre:26}" + "".join(f"{g[60 - k].item():10.1e}" for k in (1, 5, 20, 50)))
```

2. Córrelo (tarda unos segundos):

```
# Windows
python memoria.py

# macOS y Linux
python3 memoria.py
```

3. Cambia el `3.0` por `1.0` y vuelve a correrlo.

**Qué observar:** la tabla usa notación científica: `4.7e-06` significa 0,0000047. En la red simple, el gradiente que llega desde 5 pasos atrás es parecido al del último (alrededor de 0,03), desde 20 pasos es cuatro mil veces menor y desde 50 es prácticamente cero (del orden de 10⁻¹²). La LSTM con sesgo de olvido 0 se comporta igual. Con sesgo 3, el gradiente desde 50 pasos todavía es del orden de 0,02: la señal llega viva. Con sesgo 1 queda en medio. Las redes no están entrenadas: esto mide qué tan bien puede viajar la señal antes de aprender nada, que es justo lo que decide si el entrenamiento podrá descubrir una dependencia lejana. Las cifras pueden cambiar un poco con otra versión de PyTorch.

## LSTM y GRU: compuertas que deciden qué recordar

En 1997, Sepp Hochreiter y Jürgen Schmidhuber propusieron la **LSTM** (*Long Short-Term Memory*, memoria larga de corto plazo). La idea es separar dos cosas que la red simple mezcla: el estado que la red muestra hacia afuera, $h_t$, y una **celda de memoria** (*cell state*), $c_t$, que corre por su propio carril. Lo que entra y sale de la celda lo controlan **compuertas** (*gates*).

> **Imagínalo así.** Piensa en una cinta transportadora que cruza una fábrica de punta a punta, con tres operarios a su lado. El primero decide qué cajas sacar de la cinta y tirar. El segundo decide qué cajas nuevas subir. El tercero decide qué parte de lo que va en la cinta se muestra en la vitrina de la salida. Si nadie toca nada, la cinta lleva su carga intacta de un extremo al otro. Esa cinta es la celda; los operarios son las compuertas.

Una compuerta es una capa con activación **sigmoide**, que da números entre 0 y 1, multiplicada elemento a elemento por lo que controla: 1 deja pasar todo, 0 no deja pasar nada, 0,5 deja pasar la mitad. Cada compuerta mira la entrada $x_t$ y el estado anterior $h_{t-1}$ con sus propios pesos. Son tres, más un candidato:

- **Compuerta de olvido** (*forget gate*) $f_t$: cuánto conservar de cada número de la celda anterior.
- **Compuerta de entrada** (*input gate*) $i_t$: cuánto escribir de lo nuevo.
- **Candidato** (*candidate*) $g_t$: lo nuevo que se podría escribir, con activación tanh, entre −1 y 1.
- **Compuerta de salida** (*output gate*) $o_t$: cuánto de la celda mostrar en el estado $h_t$.

Con ellas, la celda y el estado se actualizan así:

$$
c_t = f_t \cdot c_{t-1} + i_t \cdot g_t \qquad h_t = o_t \cdot \tanh(c_t)
$$

La primera ecuación es la clave. La celda nueva es la vieja, multiplicada por la compuerta de olvido, **más** lo nuevo. No pasa por ninguna matriz ni por ninguna tanh. En el pase hacia atrás, el gradiente que viaja por la celda solo se multiplica por $f_t$ en cada paso. Si la red mantiene $f_t$ cerca de 1, el gradiente atraviesa decenas de pasos casi sin achicarse. Es la misma idea del atajo de ResNet del capítulo 6, quince años antes y en el tiempo: un camino aditivo por donde la señal pasa intacta. La compuerta de olvido no estaba en la versión de 1997; la agregaron Felix Gers, Jürgen Schmidhuber y Fred Cummins en 2000, y hoy es parte de toda LSTM.

*Diagrama: **La celda de una LSTM por dentro.** Arriba corre la celda c, de izquierda a derecha, como una línea gruesa: primero se multiplica por la compuerta de olvido f, después se le suma lo que deja pasar la compuerta de entrada i multiplicada por el candidato g. Abajo, el estado anterior h y la entrada x (naranja) se juntan y alimentan las cuatro compuertas, cada una con sus pesos. A la derecha, la salida h es la compuerta o por la tanh de la celda. Las notas al costado dicen qué significa que cada compuerta valga 0 o 1.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/07-redes-recurrentes.html#07-diagrama-3))

Como cada compuerta tiene sus pesos sobre $[h_{t-1}, x_t]$, una LSTM tiene cuatro veces los pesos de una RNN simple del mismo tamaño. Un consejo práctico que viene de la sección anterior y del laboratorio: iniciar el sesgo de la compuerta de olvido en un valor positivo, como 1, para que al empezar la red recuerde por defecto. Rafal Jozefowicz, Wojciech Zaremba e Ilya Sutskever mostraron en 2015 que ese detalle mejora mucho los resultados.

En 2014, Kyunghyun Cho y su equipo propusieron una versión más liviana, la **GRU** (*Gated Recurrent Unit*, unidad recurrente con compuertas). No tiene celda aparte: usa una **compuerta de actualización** (*update gate*), que decide qué fracción del estado viejo reemplazar por uno nuevo, y una **compuerta de reinicio** (*reset gate*), que decide cuánto del estado viejo mirar al calcular el nuevo. Tiene tres conjuntos de pesos en vez de cuatro y, en muchas tareas, rinde parecido a la LSTM.

> **Laboratorio interactivo: Las compuertas de una LSTM, abiertas y cerradas, mientras lee una frase**
>
> Una LSTM de tres celdas lee una frase de formulario carácter por carácter. Sus pesos están puestos a mano para que cada celda haga algo legible: la A recuerda si hay un paréntesis abierto, la B cuenta dígitos seguidos y la C recuerda que vio una coma decimal. Elige una celda y pulsa «Leer letra por letra»; toca cualquier carácter para ver la cuenta de ese paso. Prueba la frase con paréntesis anidados y escribe la tuya.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/07-redes-recurrentes.html#07-lab-2

El laboratorio muestra los tres trabajos de las compuertas. La celda A abre la entrada al ver «(» y cierra el olvido al ver «)»: entre los dos, la celda guarda un 1 sin que nadie lo toque, por largo que sea el paréntesis. La celda B acumula un cuarto por dígito, y su salida tanh se satura: distingue uno, dos y tres dígitos, pero no ocho de nueve. La celda C muestra para qué sirve la compuerta de salida: guarda «vi una coma» desde que la lee, pero solo lo «dice» cuando llega un dígito, que es cuando le importa al resto de la red. Con paréntesis anidados, la celda A falla: una sola celda no sabe contar niveles. En una LSTM entrenada nadie pone los pesos, y la mayoría de las celdas no se leen tan fácil. Pero algunas sí: en 2015, Andrej Karpathy, Justin Johnson y Li Fei-Fei encontraron, en LSTM entrenadas con texto, celdas que seguían si el texto estaba dentro de unas comillas o cuántos caracteres llevaba la línea.

> **Un caso real.** Entre 2014 y 2017, las LSTM llegaron a productos que usaban cientos de millones de personas. En 2015, Google pasó el reconocimiento de voz de su buscador a redes LSTM y contó en su blog de investigación que el sistema nuevo era más preciso y más rápido. En 2016 presentó un traductor neuronal basado en LSTM de ocho capas para el codificador y ocho para el decodificador, que reemplazó a su sistema de traducción por frases y redujo los errores de traducción en un 55 % a 85 % en varios pares de idiomas, según sus propias evaluaciones con personas. El teclado predictivo de muchos teléfonos también usó LSTM en esos años.

## Secuencia a secuencia y el cuello de botella del vector fijo

Traducir, resumir o convertir «mil doscientos cincuenta» en «1250» son tareas donde la entrada y la salida son secuencias de largos distintos. En 2014, Ilya Sutskever, Oriol Vinyals y Quoc Le, y en paralelo el equipo de Cho, propusieron la arquitectura **secuencia a secuencia** (*sequence-to-sequence*, seq2seq), con dos redes recurrentes:

- El **codificador** (*encoder*) lee toda la entrada, palabra por palabra, y su último estado queda como un resumen de la frase: un vector de tamaño fijo, por ejemplo de 256 o 1.000 números.
- El **decodificador** (*decoder*) parte de ese vector y escribe la salida de a un símbolo por vez. En cada paso, el símbolo que acaba de escribir entra como entrada del paso siguiente, hasta que escribe una marca de «fin».

> **Imagínalo así.** Es como un intérprete que escucha un discurso entero sin tomar notas y después lo repite en otro idioma. Con un saludo de dos frases, lo hace perfecto. Con un discurso de veinte minutos, recuerda bien el final y mal el principio, por mucha memoria que tenga: todo tuvo que pasar por su cabeza en un solo resumen.

El sistema funcionó sorprendentemente bien para frases cortas. Sutskever y sus colegas encontraron, además, un truco curioso: invertir el orden de la frase de entrada mejoraba los resultados, porque dejaba las primeras palabras de la entrada cerca de las primeras de la salida. Que ese truco ayudara era un síntoma. Todo lo que el decodificador sabe de la entrada tiene que pasar por **un solo vector de tamaño fijo**, el mismo para una frase de 4 palabras que para una de 40. Ese vector es un **cuello de botella** (*bottleneck*): con frases largas, la calidad caía, y lo primero que se perdía era el principio.

*Diagrama: **Secuencia a secuencia y su cuello de botella.** A la izquierda, el codificador (morado) lee «mil doscientos cincuenta pesos», un estado por palabra. Todo lo que leyó queda en un único vector fijo (gris), marcado como cuello de botella. A la derecha, el decodificador parte de ese vector y escribe 1, 2, 5, 0 y fin (rosa); las flechas punteadas muestran que cada salida entra al paso siguiente. Abajo, el problema y la salida que se encontró: la atención.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/07-redes-recurrentes.html#07-diagrama-4))

## El puente hacia la atención: el Transformer está en Modelos de IA

La salida del cuello de botella fue dejar que el decodificador mire **todos** los estados del codificador, no solo el último. En 2014, Dzmitry Bahdanau, Kyunghyun Cho y Yoshua Bengio agregaron al decodificador un mecanismo que, en cada paso, asigna un peso a cada estado del codificador según cuánto sirve para la palabra que va a escribir, y usa el promedio ponderado. Al escribir «2», el decodificador puede mirar sobre todo el estado de «doscientos». Ese mecanismo se llama **atención** (*attention*).

> **Imagínalo así.** Volviendo al intérprete: ahora toma notas durante el discurso, una por frase, y al traducir cada parte vuelve a mirar la nota que corresponde. Ya no depende de recordarlo todo en un resumen: tiene a mano todo lo que escuchó y elige qué mirar.

Con atención, la traducción de frases largas dejó de degradarse. Y en 2017, un equipo de Google publicó «Attention Is All You Need», que dio el paso radical: quitar la recurrencia por completo y construir la red solo con atención. Ese es el **Transformer**. Sin recurrencia, todas las posiciones se calculan a la vez, lo que aprovecha las tarjetas gráficas mucho mejor que una RNN, y cada palabra puede mirar directamente a cualquier otra, sin cadenas de multiplicaciones que desvanezcan la señal. Los modelos de lenguaje actuales son Transformers. Cómo funcionan la atención y el Transformer por dentro está en [Modelos de IA](https://aaramirez.github.io/modelos-de-ia/temario.html).

Las redes recurrentes no desaparecieron. Siguen siendo útiles cuando la secuencia llega de a poco y hay que responder en el momento con poca memoria y poco cálculo: un sensor, un dispositivo chico, una serie de tiempo que se actualiza cada minuto. Y algunas arquitecturas recientes recuperan la idea de un estado que se actualiza paso a paso, buscando lo mejor de los dos mundos.

> **En la práctica.** **El monto en letras.** Paula armó un piloto: la CNN lee cada dígito del monto en números, y una red secuencia a secuencia con LSTM convierte el monto en letras, leído por el escáner carácter por carácter, en dígitos; si los dos no coinciden, la casilla va a Rosa. Con montos cortos funcionó bien; con montos largos, del estilo «un millón doscientos treinta y cuatro mil…», empezó a fallar en las primeras cifras, el cuello de botella que describe el capítulo. Bruno señaló el otro costo: la LSTM procesa carácter por carácter y no aprovecha el paralelismo del servidor. Paula anotó la conclusión para Simón: para campos cortos, las recurrentes alcanzan; para textos largos, el camino es la atención.

## La idea clave

Una red recurrente lee una secuencia paso a paso con el mismo bloque y los mismos pesos, y lleva un estado que funciona como memoria; por eso acepta secuencias de cualquier largo. Se entrena desplegándola en el tiempo y aplicando la retropropagación de siempre, con los gradientes de cada peso sumados en todos los pasos. Esa cadena de pasos es su debilidad: el gradiente se multiplica en cada paso, y se desvanece o explota. La LSTM y la GRU agregan compuertas que deciden qué olvidar, qué escribir y qué mostrar, y una celda que suma en vez de multiplicar, por donde la señal viaja lejos. Compartir pesos en el tiempo y las compuertas como solución al gradiente que se desvanece son las dos ideas del capítulo; el cuello de botella del vector fijo y la falta de paralelismo explican por qué la atención tomó el relevo.

## Pruébate

### Pruébate

- **¿Qué significa que una RNN comparte pesos en el tiempo, y qué ventaja da?**
  Respuesta: Que el mismo bloque, con las mismas matrices W, U y V, se aplica en cada paso de la secuencia. Así la red acepta secuencias de cualquier largo con un número fijo de pesos, y lo que aprende en una posición sirve en todas.
- **¿Por qué en la retropropagación en el tiempo el gradiente de W es una suma?**
  Respuesta: Porque W se usó en cada paso de la secuencia desplegada; su gradiente total es la suma de lo que contribuyó en cada uno de esos usos.
- **Si en cada paso hacia atrás el gradiente se multiplica por 0,5, ¿cuánto queda después de 10 pasos?**
  Respuesta: 0,5¹⁰ ≈ 0,001: menos de una milésima del original.
- **¿Qué hace el recorte del gradiente y qué problema resuelve?**
  Respuesta: Si la norma del gradiente pasa de un límite, lo achica hasta ese límite sin cambiar su dirección. Resuelve la explosión del gradiente, no su desvanecimiento.
- **¿Por qué la celda de una LSTM deja pasar el gradiente mejor que el estado de una RNN simple?**
  Respuesta: Porque se actualiza sumando: c_t = f·c_{t−1} + i·g. En el pase hacia atrás, por ese camino el gradiente solo se multiplica por la compuerta de olvido, que puede estar cerca de 1, en vez de por una matriz y la derivada de tanh en cada paso.
- **¿Cuál es el cuello de botella de seq2seq y cómo lo resolvió la atención?**
  Respuesta: Que toda la entrada tiene que resumirse en un único vector de tamaño fijo, el último estado del codificador. La atención deja que el decodificador mire todos los estados del codificador y pese cada uno en cada paso.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es una red recurrente bidireccional y por qué no sirve para predecir el carácter siguiente en tiempo real?
   Pista: busca «bidirectional RNN».
2. ¿Qué es la técnica de *teacher forcing* para entrenar decodificadores y qué problema causa al momento de usar el modelo?
   Pista: busca «teacher forcing exposure bias».
3. ¿Qué es la búsqueda en haz (*beam search*) y por qué un traductor no se queda siempre con la palabra más probable en cada paso?
   Pista: busca «beam search decoding».
4. ¿Qué es CTC (*Connectionist Temporal Classification*) y cómo permite reconocer voz o escritura sin saber dónde empieza y termina cada letra?
   Pista: busca el artículo de Graves y otros (2006).
5. ¿Qué son los modelos de espacio de estados como Mamba y en qué se parecen y se diferencian de una red recurrente?
   Pista: busca «Mamba selective state space model 2023».

## Para saber más

### Para saber más

- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) · la explicación ilustrada de Christopher Olah, la más citada sobre LSTM, en inglés
- [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) · Andrej Karpathy entrena RNN de caracteres con textos y muestra qué aprenden sus celdas, en inglés
- [Deep Learning, capítulo 10](https://www.deeplearningbook.org/contents/rnn.html) · redes recurrentes y modelos de secuencias en el libro de Goodfellow, Bengio y Courville, en inglés
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) · el artículo de Bahdanau, Cho y Bengio que introdujo la atención, en inglés
