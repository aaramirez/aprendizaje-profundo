---
titulo: "Optimización: SGD, momento, Adam y la tasa de aprendizaje"
curso: "Aprendizaje profundo"
posicion: "Capítulo 04 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Optimización: SGD, momento, Adam y la tasa de aprendizaje

*Saber hacia dónde baja la pérdida no dice cuánto avanzar ni cómo. Este capítulo recorre los optimizadores que mueven los pesos de una red, del descenso por gradiente con minilotes a Adam, y muestra por qué la tasa de aprendizaje es la perilla que se ajusta primero.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html.

## Descenso por gradiente: un paso en la dirección que más baja

Paula Medina tiene lista su red densa de referencia: 196 entradas, 64 neuronas ocultas con ReLU y 10 salidas con softmax, 13.258 pesos en total. En el capítulo 3 aprendió a calcular, con un solo recorrido hacia atrás, cuánto cambia la pérdida si se mueve cada uno de esos pesos. Ahora tiene que usar ese cálculo para entrenar, y hace una prueba sencilla: la misma red, los mismos 1.500 dígitos de la muestra, dos maneras de mover los pesos. Con la primera llega a 88,6 % de aciertos en los 500 dígitos de prueba en 20 vueltas por los datos; con la segunda, a 89,4 % en la mitad del tiempo.

Bruno Salgado, el ingeniero que mantiene el escáner, mira las dos cifras y pregunta lo que le importa a él: «Si la red y los datos son los mismos, ¿qué cambió?». Cambió el **optimizador** (*optimizer*): el algoritmo que decide, con el gradiente en la mano, cuánto y hacia dónde mover cada peso. Es el tema de este capítulo.

> **Imagínalo así.** Imagina que buscas el punto más hondo de una piscina vacía con los ojos vendados. No ves el fondo, pero con los pies sientes hacia dónde se inclina el piso. Das un paso hacia abajo, vuelves a tantear, das otro. Cuánto mide cada paso es decisión tuya: si son cortos, tardas una eternidad; si son saltos, puedes pasar por encima del hoyo y caer en la pared de enfrente.

El piso de la piscina es el **paisaje de pérdida** del capítulo 2: la pérdida como una superficie sobre los pesos. Lo que sienten los pies es el **gradiente** (*gradient*), el vector con la derivada de la pérdida respecto a cada peso, que apunta hacia donde la pérdida sube más rápido. El **descenso por gradiente** (*gradient descent*) da un paso en sentido contrario:

$$
w \leftarrow w - \eta \, g
$$

Cada peso $w$ se corre un poco en contra de su componente del gradiente $g$. El número $\eta$ (la letra griega eta) es la **tasa de aprendizaje** (*learning rate*): el largo del paso. No se aprende de los datos; se elige antes de entrenar, y por eso es un **hiperparámetro** (*hyperparameter*). Si quieres repasar qué es un gradiente y de dónde sale la regla, está en [Mate para ML](https://aaramirez.github.io/mate/); el descenso por gradiente aplicado a una regresión está en [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html).

Lo que el capítulo 3 dejó listo es el gradiente. Lo que falta decidir es todo lo demás: con cuántos ejemplos se calcula, qué tan largo es el paso, si el paso recuerda los anteriores, si cada peso tiene su propio paso, si el paso cambia durante el entrenamiento y desde dónde se empieza. Cada una de esas decisiones es una sección de este capítulo.

*Diagrama: **Un paso de entrenamiento.** Se lee de izquierda a derecha y vuelve al principio. Un minilote de 32 dígitos pasa hacia adelante por la red (azul), se mide la pérdida (rosa), el pase hacia atrás entrega el gradiente de los 13.258 pesos (ámbar) y el optimizador mueve los pesos. Abajo a la derecha, lo que cada optimizador recuerda de un paso al siguiente: SGD no recuerda nada, el momento guarda una velocidad por peso y Adam dos promedios por peso. La caja de abajo hace la cuenta: con 1.500 dígitos y minilotes de 32, una época son 47 pasos.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html#04-diagrama-1))

## Por lotes, estocástico y por minilotes

La pérdida de la red es un promedio sobre los ejemplos de entrenamiento, y su gradiente también. Calcularlo exacto obliga a pasar todos los ejemplos hacia adelante y hacia atrás antes de dar un solo paso. Eso es el **descenso por gradiente por lotes** (*batch gradient descent*): con los 60.000 dígitos de MNIST, un paso por cada recorrido completo de los datos.

El extremo opuesto es dar un paso después de cada ejemplo. Es el **descenso por gradiente estocástico** o **SGD** (*Stochastic Gradient Descent*): estocástico porque el gradiente de un solo dígito, elegido al azar, es una estimación ruidosa del verdadero. Apunta más o menos hacia abajo, pero tiembla. La idea es vieja: Herbert Robbins y Sutton Monro la publicaron en 1951, mucho antes de las redes.

> **Imagínalo así.** Para saber qué opina un país, no hace falta preguntarle a cada habitante: una encuesta bien hecha a mil personas da una respuesta muy parecida, con algo de error. Preguntarle a una sola persona es barato, pero su opinión puede estar lejísimos del promedio. El minilote es la encuesta: suficientes ejemplos para que el gradiente apunte bien, pocos para que cada paso sea barato.

En la práctica se usa el término medio: el **minilote** (*mini-batch*), un grupo de 32, 64, 128 o 256 ejemplos tomados al azar. Se promedia el gradiente del grupo y se da un paso. Dos palabras más que aparecen en cualquier registro de entrenamiento: una **época** (*epoch*) es una pasada completa por los datos de entrenamiento, y un **paso** o **iteración** (*step*, *iteration*) es una actualización de los pesos. Con los 1.500 dígitos de la muestra y minilotes de 32, una época son 47 pasos; con los 60.000 de MNIST y minilotes de 64, son 938. Por costumbre, casi todas las bibliotecas llaman «SGD» al descenso con minilotes, y este curso también.

El minilote no gana solo por estadística. Gana por la máquina. Una **GPU** (*Graphics Processing Unit*, unidad de procesamiento gráfico) multiplica matrices grandes en paralelo, y pasar 64 dígitos juntos cuesta casi lo mismo que pasar uno. Bruno lo traduce a su idioma: en el servidor de la oficina, con un procesador común o **CPU** (*Central Processing Unit*, unidad central de procesamiento), el tamaño del minilote importa menos; con una GPU, un minilote chico la deja casi ociosa. El capítulo 10 vuelve sobre eso.

El ruido del minilote tampoco es puro defecto. Un gradiente que tiembla puede sacar al optimizador de un lugar donde el gradiente exacto lo dejaría quieto, como se verá en el laboratorio de la sección del momento.

*Diagrama: **Tres maneras de calcular el gradiente.** Los tres paneles muestran la misma pérdida con dos pesos, como curvas de nivel alrededor del mínimo (punto verde), y el camino desde el mismo punto de partida (punto negro). Con todo el lote, el camino es liso pero cada paso usa los 1.500 ejemplos. Con un ejemplo por paso, el camino tiembla mucho y da 1.500 pasos baratos por época. Con minilotes de 32, tiembla un poco, da 47 pasos por época y le saca provecho a la GPU.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html#04-diagrama-2))

## La tasa de aprendizaje: muy chica, muy grande y justa

De todos los hiperparámetros de una red, la tasa de aprendizaje es el que más cambia el resultado. Paula lo comprueba con la red de referencia, SGD, minilotes de 32 y 12 épocas, cambiando solo $\eta$:

| Tasa η | Exactitud en prueba al final | Qué pasa |
|---|---|---|
| 0,003 | 49,2 % | baja derecho, pero muy despacio |
| 0,3 | 88,6 % | baja rápido y se aplana |
| 2 | entre 26 % y 76 %, a saltos | rebota de una ladera a la otra |
| 3,9 | 10 % desde la segunda época | se rompe y queda adivinando |

Con la tasa chica, la pérdida baja como debe, pero en 12 épocas apenas llegó a la mitad del camino. Con la tasa grande, cada paso cruza el fondo del valle y cae del otro lado; la pérdida sube y baja sin asentarse. Con la tasa enorme pasa algo peor: los primeros pasos son tan largos que muchas neuronas ReLU quedan con sumas negativas para todos los dígitos, dejan de responder y ya no reciben gradiente. La red queda **muerta** y responde siempre lo mismo. Eso se llama **divergencia** (*divergence*), y ningún número de épocas la arregla: hay que bajar la tasa y empezar de nuevo.

> **Laboratorio interactivo: Mueve la tasa de aprendizaje y mira la curva de pérdida: lenta, justa, oscilante y divergente**
>
> La red de referencia entrena con los 1.500 dígitos de la muestra (MNIST, LeCun, Cortes y Burges, 1998) durante 12 épocas, en tu navegador. Prueba las cuatro tasas de ejemplo: cada intento queda dibujado en gris para comparar. Después elige la tasa oscilante y cambia el calendario a «Escalonado»: mira cómo termina la curva.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html#04-lab-2

¿Cómo se elige la tasa sin probar cien valores? Tres costumbres ayudan. Primera: se prueba en escala logarítmica (0,001, 0,01, 0,1, 1), porque lo que importa es el orden de magnitud. Segunda: se busca la tasa más grande que todavía baja de forma estable y se usa algo menos; en la tabla, la curva de 0,3 está cerca de ese borde. Tercera: se mira la curva de pérdida de las primeras épocas, no solo la cifra final, porque la forma de la curva dice en cuál de las cuatro filas estás.

### Práctica (en la terminal): Tres optimizadores con los 60.000 dígitos

Vas a entrenar la red 784-64-10 de la práctica del capítulo 3 con tres optimizadores y luego con cinco tasas distintas, todo con numpy. Necesitas la carpeta `digitos` con `datos/mnist.npz` del capítulo 1.

1. Entra a la carpeta y activa el entorno:

```
# Windows
cd $HOME\digitos
.venv\Scripts\activate

# macOS y Linux
cd ~/digitos
source .venv/bin/activate
```

2. Guarda este programa como `optimizadores.py`:

```
"""La misma red 784-64-10 entrenada con SGD, momento y Adam, y un barrido de la tasa de aprendizaje."""
import time
import numpy as np

d = np.load("datos/mnist.npz")
X_ent = d["x_train"].reshape(-1, 784) / 255.0
X_pru = d["x_test"].reshape(-1, 784) / 255.0
y_ent, y_pru = d["y_train"], d["y_test"]

def crear(semilla=42):
    rng = np.random.default_rng(semilla)
    return [rng.normal(0, np.sqrt(2 / 784), (784, 64)), np.zeros(64),     # He para ReLU
            rng.normal(0, np.sqrt(2 / 64), (64, 10)), np.zeros(10)]

def adelante(P, X):
    W1, b1, W2, b2 = P
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    z2 = a1 @ W2 + b2
    z2 = z2 - z2.max(axis=1, keepdims=True)
    p = np.exp(z2) / np.exp(z2).sum(axis=1, keepdims=True)
    return z1, a1, p

def gradientes(P, X, y):
    W1, b1, W2, b2 = P
    z1, a1, p = adelante(P, X)
    n = len(y)
    dz2 = p.copy(); dz2[np.arange(n), y] -= 1; dz2 /= n
    dz1 = (dz2 @ W2.T) * (z1 > 0)
    return [X.T @ dz1, dz1.sum(axis=0), a1.T @ dz2, dz2.sum(axis=0)]

class SGD:
    def __init__(self, P, tasa): self.P, self.tasa = P, tasa
    def paso(self, G):
        for p, g in zip(self.P, G):
            p -= self.tasa * g

class Momento:
    def __init__(self, P, tasa, beta=0.9):
        self.P, self.tasa, self.beta = P, tasa, beta
        self.v = [np.zeros_like(p) for p in P]          # una velocidad por peso
    def paso(self, G):
        for p, g, v in zip(self.P, G, self.v):
            v *= self.beta; v += g                      # v = beta*v + g
            p -= self.tasa * v

class Adam:
    def __init__(self, P, tasa, b1=0.9, b2=0.999, eps=1e-8):
        self.P, self.tasa, self.b1, self.b2, self.eps, self.t = P, tasa, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in P]          # promedio de g
        self.s = [np.zeros_like(p) for p in P]          # promedio de g al cuadrado
    def paso(self, G):
        self.t += 1
        for p, g, m, s in zip(self.P, G, self.m, self.s):
            m *= self.b1; m += (1 - self.b1) * g
            s *= self.b2; s += (1 - self.b2) * g * g
            m_hat = m / (1 - self.b1 ** self.t)         # corrección de los primeros pasos
            s_hat = s / (1 - self.b2 ** self.t)
            p -= self.tasa * m_hat / (np.sqrt(s_hat) + self.eps)

def entrenar(Opt, tasa, epocas, n=60000, lote=64):
    P = crear()
    opt = Opt(P, tasa)
    rng = np.random.default_rng(0)
    res = []
    for _ in range(epocas):
        orden = rng.permutation(n)
        for k in range(0, n, lote):
            idx = orden[k:k + lote]
            opt.paso(gradientes(P, X_ent[idx], y_ent[idx]))
        p = adelante(P, X_pru)[2]
        perdida = -np.log(p[np.arange(len(y_pru)), y_pru] + 1e-12).mean()
        res.append((perdida, (p.argmax(1) == y_pru).mean()))
    return res

print("1) Tres optimizadores, 3 épocas con los 60.000 dígitos (exactitud en los 10.000 de prueba)")
for nombre, Opt, tasa in [("SGD", SGD, 0.1), ("Momento", Momento, 0.01), ("Adam", Adam, 0.001)]:
    t0 = time.time()
    res = entrenar(Opt, tasa, 3)
    curva = "  ".join(f"{a:.2%}" for _, a in res)
    print(f"   {nombre:<8} tasa {tasa:<6} {curva}   pérdida final {res[-1][0]:.3f}   {time.time() - t0:.0f} s")

print("2) SGD con distintas tasas: 1 época con 20.000 dígitos")
for tasa in [0.001, 0.01, 0.1, 1.0, 5.0]:
    perdida, acc = entrenar(SGD, tasa, 1, n=20000)[0]
    print(f"   tasa {tasa:<6} pérdida {perdida:7.3f}   exactitud {acc:.2%}")
```

3. Córrelo (tarda entre medio minuto y dos minutos, según el equipo):

```
# Windows
python optimizadores.py

# macOS y Linux
python3 optimizadores.py
```

4. Cambia la tasa del momento de `0.01` a `0.1` y vuelve a correrlo.

**Qué observar:** en tres épocas, SGD con tasa 0,1 llega a 95,75 %, el momento con tasa 0,01 a 95,56 % y Adam con 0,001 a 96,52 %, con la pérdida más baja (0,117). Fíjate en las tasas: el momento con 0,01 y β = 0,9 se comporta casi como SGD con 0,1, porque la velocidad acumula unos diez gradientes. Con tasa 0,1, su paso efectivo es diez veces mayor; en esta red todavía es estable y llega a 96,51 %, empatado con Adam: elegir bien la tasa pesa tanto como elegir el optimizador. En el barrido, 0,001 se queda en 34,47 %, 0,01 en 82,30 %, 0,1 y 1,0 rondan el 91 % y 5,0 cae a 10,32 %: la red murió, como la fila «se rompe» de la tabla. Los decimales y los segundos pueden cambiar con otra versión de numpy y otro equipo.

## Momento y Nesterov: la bola que rueda

El descenso por gradiente tiene un defecto que se ve en cuanto el paisaje no es un tazón redondo. Muchas pérdidas de redes tienen **valles alargados**: muy empinados de lado y casi planos a lo largo. Ahí el gradiente apunta sobre todo hacia la pared de enfrente, no hacia el fondo del valle. SGD rebota de pared en pared y avanza poco a lo largo. Si sube la tasa para avanzar más, los rebotes crecen y se sale.

> **Imagínalo así.** Una canica que rueda por un tobogán ondulado no se detiene en cada bache: trae velocidad. En la dirección en que el tobogán baja siempre, la velocidad se acumula. En la dirección en que la canica va y viene de un borde al otro, los empujones se cancelan. Eso es el momento: el paso de ahora recuerda los pasos anteriores.

El **momento** (*momentum*), propuesto por Boris Polyak en 1964, le agrega al optimizador una **velocidad** $v$ por peso:

$$
v \leftarrow \beta \, v + g \qquad\qquad w \leftarrow w - \eta \, v
$$

El número $\beta$ (beta), casi siempre 0,9, dice cuánto se conserva de la velocidad anterior. Con 0,9, la velocidad es una suma de los gradientes recientes en la que cada uno pesa 0,9 veces lo que pesaba el siguiente: en la práctica, acumula unos diez gradientes. Los que apuntan siempre igual se suman; los que cambian de signo en cada paso se cancelan.

El **gradiente acelerado de Nesterov** (*Nesterov accelerated gradient*), de Yurii Nesterov en 1983, hace un ajuste fino: en vez de medir la pendiente donde está la bola, la mide un poco más adelante, donde la velocidad la va a llevar. Si ahí el piso ya empieza a subir, frena antes. En PyTorch, los dos son opciones del mismo optimizador: `torch.optim.SGD(red.parameters(), lr=0.01, momentum=0.9, nesterov=True)`.

> **Laboratorio interactivo: Optimizadores compitiendo sobre una superficie: SGD, momento y Adam salen del mismo punto**
>
> Cada superficie es una pérdida con solo dos pesos, para poder verla desde arriba como un mapa de curvas de nivel. Pulsa «Correr» en el valle alargado y mira los caminos. Después prueba «Dos valles» y enciende Nesterov; cambia a «Un ejemplo (estocástico)» y mira qué le pasa a SGD. En «Punto de silla», compara cuánto tarda cada uno en salir.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html#04-lab-1

Los números del laboratorio, con las tasas que trae cada superficie, cuentan la historia:

- En el **valle alargado**, SGD llega a una pérdida de 0,001 en 97 pasos, el momento en 79 y Nesterov en 23. El momento convierte los rebotes en avance.
- En **dos valles**, SGD, RMSProp y Adam se quedan en el **mínimo local** (*local minimum*) de la derecha, un valle que no es el más hondo. El momento y Nesterov traen tanta velocidad que pasan la loma y llegan al **mínimo global** (*global minimum*). Y si cambias el gradiente a «Un ejemplo», el ruido también saca a SGD del valle chico.
- En el **punto de silla** (*saddle point*), un lugar que es mínimo en una dirección y máximo en otra, el gradiente casi se anula y SGD tarda 180 pasos en escapar; el momento, 81.

Un aviso: estas superficies tienen dos pesos y la red de Paula tiene 13.258. En muchas dimensiones, los mínimos locales malos resultan menos problemáticos de lo que sugiere el dibujo, y los puntos de silla y las mesetas, más. La intuición del momento, en cambio, se mantiene.

## AdaGrad, RMSProp y Adam: una tasa por peso

El momento resuelve los rebotes, pero deja otro problema: todos los pesos usan la misma tasa. En la red de dígitos hay pesos que reciben gradientes grandes en cada paso (los que conectan los píxeles del centro de la imagen, donde casi siempre hay tinta) y pesos que casi nunca los reciben (los de las esquinas, casi siempre en blanco). Una tasa que sirve para unos es demasiado grande o demasiado chica para los otros.

> **Imagínalo así.** Un grupo de excursionistas cruza un terreno mixto. El que camina por piedra suelta acorta el paso; el que va por un llano lo alarga. Nadie le impone al grupo un largo de paso único: cada uno lo ajusta según lo que viene pisando. Los optimizadores adaptativos le dan a cada peso su propio largo de paso, según los gradientes que ha recibido.

**AdaGrad** (*Adaptive Gradient*, gradiente adaptativo), de John Duchi y otros en 2011, divide el paso de cada peso por la raíz de la suma de todos sus gradientes al cuadrado. Un peso que ha recibido gradientes grandes da pasos cada vez más cortos; uno que casi no los recibe conserva pasos largos. Su defecto es que la suma solo crece, así que con el tiempo todos los pasos se encogen hasta casi cero.

**RMSProp** (*Root Mean Square Propagation*, propagación de la raíz cuadrática media) lo corrige cambiando la suma por un promedio que olvida lo viejo. Geoffrey Hinton lo presentó en 2012 en las diapositivas de un curso en línea, sin artículo, y aun así se volvió estándar.

**Adam** (*Adaptive Moment Estimation*, estimación adaptativa de momentos), de Diederik Kingma y Jimmy Ba en 2014, junta las dos ramas: el momento y la tasa por peso de RMSProp. Lleva dos promedios por peso: $m$, el promedio de los gradientes (la velocidad), y $s$, el promedio de los gradientes al cuadrado (qué tan grandes suelen ser):

$$
m \leftarrow \beta_1 m + (1-\beta_1)\, g
$$

$$
s \leftarrow \beta_2 s + (1-\beta_2)\, g^2
$$

$$
w \leftarrow w - \eta \, \frac{\hat m}{\sqrt{\hat s} + \varepsilon}
$$

Los sombreros en $\hat m$ y $\hat s$ son una **corrección de sesgo** (*bias correction*): como los dos promedios arrancan en cero, en los primeros pasos subestiman los valores reales, y se dividen por un factor que compensa. El pequeño $\varepsilon$ (épsilon) evita dividir por cero. Los valores por omisión, $\eta = 0{,}001$, $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$ y $\varepsilon = 10^{-8}$, funcionan sorprendentemente bien en problemas muy distintos. Con ellos, la red de Paula llegó a 89,4 % en 20 épocas, contra 88,6 % de SGD con tasa 0,1.

Ojo con la escala: en Adam, el cociente $\hat m / \sqrt{\hat s}$ vale más o menos 1 cuando los gradientes son estables, así que cada peso se mueve más o menos $\eta$ por paso, sea cual sea el tamaño de su gradiente. Por eso las tasas de Adam (0,001) y de SGD (0,1) no se comparan, y por eso el laboratorio tiene dos controles de tasa. En la superficie **banana**, un valle curvo donde la pendiente cambia mucho de un lugar a otro, se ve la ventaja: con la tasa que aguanta la pared más empinada, SGD no llega al mínimo en 500 pasos, y Adam llega en 101.

*Diagrama: **De dónde viene Adam.** A la izquierda, SGD (1951). Hacia arriba sale la rama de la inercia: el momento de Polyak (1964) y Nesterov (1983), que mira la pendiente un poco más adelante. Hacia abajo, la rama de una tasa por peso: AdaGrad (2011), que divide por la suma de los gradientes al cuadrado, y RMSProp (2012), que la cambia por un promedio que olvida. Adam (2014, en rosa) junta las dos ramas. AdamW (2017) separa el decaimiento de pesos, el tema del capítulo 5. Cada caja trae su regla en una línea.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html#04-diagrama-3))

¿Adam siempre gana? No. En varios problemas de visión, SGD con momento y un buen calendario termina con un modelo que generaliza un poco mejor, y muchos resultados de referencia en ImageNet se lograron así. Pero Adam es mucho menos exigente: funciona razonablemente con sus valores por omisión, mientras que SGD necesita que alguien busque la tasa. Por eso es el punto de partida razonable. En PyTorch: `torch.optim.Adam(red.parameters(), lr=1e-3)`, y su variante `torch.optim.AdamW`, que hoy es la más usada para entrenar modelos grandes.

### Práctica (en el navegador): El momento, en el artículo interactivo de Distill

Distill publicó en 2017 «Why Momentum Really Works», de Gabriel Goh: un artículo con gráficos que se mueven. Es gratuito y no pide registro.

1. Abre [distill.pub/2017/momentum](https://distill.pub/2017/momentum/). El primer gráfico muestra un descenso sobre una superficie alargada, con dos controles: el tamaño del paso (*step-size*, α, la tasa de aprendizaje) y el momento (*momentum*, β).
2. Pon el momento en 0 y sube el paso de a poco: busca el valor desde el que el camino empieza a rebotar y el valor desde el que se sale.
3. Con un paso intermedio, sube el momento a 0,9 y luego a 0,99.

**Qué observar:** sin momento, el camino avanza despacio a lo largo del valle; con 0,9 llega mucho antes, y con 0,99 da vueltas alrededor del mínimo antes de asentarse, porque arrastra demasiada velocidad. Es lo mismo que viste en el laboratorio del valle alargado. El artículo usa α para la tasa; este capítulo usa η. El resto del texto tiene matemática más avanzada que la de este curso: los gráficos se entienden sin ella.

## Calendarios de la tasa: calentamiento, decaimiento y coseno

En el laboratorio de la tasa, la curva «justa» baja rápido y después tiembla alrededor de un valor: cerca del fondo, un paso que antes era útil ahora es demasiado largo, sobre todo con el ruido de los minilotes. La solución es no usar la misma tasa todo el tiempo.

> **Imagínalo así.** Cuando estacionas un carro, vas rápido por la calle, frenas al acercarte al lugar y entras al espacio a vuelta de rueda. Nadie estaciona a la velocidad de la avenida. Un calendario de la tasa hace lo mismo: pasos largos lejos del mínimo, pasos cortos al llegar.

Un **calendario de la tasa** (*learning rate schedule*) es una regla que cambia $\eta$ según el paso o la época. Los más comunes:

- **Escalonado** (*step decay*): se divide la tasa por 10 en algunas épocas fijas, por ejemplo a la mitad y a los tres cuartos del entrenamiento.
- **Coseno** (*cosine annealing*, recocido coseno): la tasa baja siguiendo media onda de coseno, suave al principio, más rápido en el medio y suave al final, hasta casi cero. Lo popularizaron Ilya Loshchilov y Frank Hutter en 2016.
- **Calentamiento** (*warmup*): durante los primeros cientos o miles de pasos, la tasa sube desde casi cero hasta su valor máximo. Al principio los pesos son aleatorios, los gradientes son grandes y erráticos y, en Adam, los promedios todavía no se estabilizaron; un paso grande en ese momento puede arruinar la red. Casi todos los modelos grandes se entrenan con calentamiento seguido de coseno.

Con la tasa justa (0,3), el calendario apenas cambia la cifra final: las tres variantes terminan cerca de 88,6 %. Con la tasa oscilante (cerca de 2) sí se nota. La tasa constante termina saltando entre 70,6 % y 76,0 % en las tres últimas épocas; el calendario escalonado, al dividir la tasa por 10 a mitad de camino, deja la red quieta en 76,2 %, y el coseno con calentamiento la deja en 78,2 %. El calendario no salva una tasa mal elegida, pero hace que el final del entrenamiento se asiente.

*Diagrama: **Cuatro calendarios de la tasa.** En cada panel, el eje horizontal son los pasos de entrenamiento y el vertical la tasa. Constante: igual de principio a fin. Escalonado: cae a la décima parte a la mitad y otra vez a los tres cuartos. Calentamiento más coseno: sube en unos pocos pasos y baja suave hasta casi cero. Un ciclo: sube hasta el máximo durante un tercio del entrenamiento y baja. Debajo de cada uno, su nombre en PyTorch, en `torch.optim.lr_scheduler`.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html#04-diagrama-4))

En PyTorch, el calendario es un objeto aparte que envuelve al optimizador: `StepLR`, `CosineAnnealingLR`, `LinearLR` para el calentamiento y `SequentialLR` para encadenarlos, u `OneCycleLR`. Se llama a `scheduler.step()` después de cada paso o de cada época, según el calendario.

> **Un caso real.** En 2017, un equipo de investigación de Facebook entrenó una ResNet-50 con todo ImageNet (1,28 millones de fotos) en una hora, repartiendo cada paso entre 256 GPU con minilotes de 8.192 imágenes. El obstáculo era que los minilotes tan grandes solían dar modelos peores. Lo resolvieron con dos reglas de este capítulo. La primera, la **regla de escala lineal** (*linear scaling rule*): si el minilote se multiplica por $k$, la tasa también. La segunda, un **calentamiento gradual** de cinco épocas, porque esa tasa enorme desde el primer paso hacía divergir la red. Con eso alcanzaron la misma exactitud que con minilotes de 256. El artículo, «Accurate, Large Minibatch SGD», sigue siendo la referencia de cómo entrenar con muchas GPU a la vez.

## Inicializar los pesos: Xavier y He

Falta la última decisión, que en realidad es la primera: desde dónde se empieza a bajar. Los pesos iniciales no pueden ser todos iguales, por ejemplo cero: todas las neuronas de una capa calcularían lo mismo, recibirían el mismo gradiente y seguirían siendo iguales para siempre. Se inicializan al azar. La pregunta es con qué tamaño.

> **Imagínalo así.** En el juego del teléfono descompuesto, un mensaje pasa de oído en oído por una fila de diez personas. Si cada una habla un poco más bajo que la anterior, al final no se oye nada. Si cada una habla un poco más fuerte, al final es un grito. Para que el mensaje llegue entero, cada persona tiene que hablar más o menos al mismo volumen que escuchó.

Cada capa multiplica su entrada por una matriz de pesos. Si los pesos son chicos, la señal se achica capa tras capa; si son grandes, crece. Con 10 capas, «un poco» se multiplica diez veces. Y lo mismo le pasa al gradiente cuando vuelve, como viste en el capítulo 3 con los gradientes que se desvanecen y que explotan. El tamaño justo depende de cuántas entradas tiene cada neurona, el **fan-in** (*fan-in*, abanico de entrada): con 128 entradas, cada neurona suma 128 productos, y la varianza de esa suma crece con 128.

- La **inicialización de Xavier** o **de Glorot** (*Xavier/Glorot initialization*), de Xavier Glorot y Yoshua Bengio en 2010, elige pesos con varianza $2 / (n_{\text{entrada}} + n_{\text{salida}})$. Mantiene estable la señal en las dos direcciones cuando la activación es simétrica, como tanh.
- La **inicialización de He** o **de Kaiming** (*He/Kaiming initialization*), de Kaiming He y otros en 2015, usa varianza $2 / n_{\text{entrada}}$. El 2 compensa que ReLU pone en cero la mitad de las sumas, lo que corta la varianza a la mitad en cada capa.

> **Laboratorio interactivo: Inicializa una red de 10 capas y mira si la señal sobrevive**
>
> Esta red tiene 10 capas ocultas de 128 neuronas y recibe 256 ejemplos al azar. Los histogramas muestran las activaciones de cada capa y la gráfica de abajo, en escala logarítmica, el tamaño de la señal que va hacia adelante y del gradiente que vuelve. Recorre las cuatro inicializaciones con tanh y después con ReLU.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/04-optimizacion.html#04-lab-3

Lo que muestra el laboratorio, capa por capa:

| Activación e inicialización | Desviación de las activaciones en la capa 10 | Qué pasa |
|---|---|---|
| tanh, σ = 0,01 | 3,3 × 10⁻¹⁰ | la señal desaparece |
| tanh, σ = 1 | 0,963, con 81 % saturadas | las neuronas se pegan a −1 y 1 y el gradiente se descontrola |
| tanh, Xavier | baja despacio de 0,631 a 0,222 | funciona |
| ReLU, σ = 0,01 | 1,2 × 10⁻¹¹ | la señal desaparece |
| ReLU, σ = 1 | 1,2 × 10⁹ | la señal explota |
| ReLU, Xavier | cae de 0,585 a 0,035 | se apaga poco a poco |
| ReLU, He | se mantiene: de 0,827 a 1,1 | funciona |

La red de referencia del curso usa He porque sus neuronas ocultas son ReLU. PyTorch, por omisión, inicializa `nn.Linear` con una variante de la familia Kaiming que da pesos algo más chicos; si quieres exactamente Xavier o He, se pide con `torch.nn.init.xavier_normal_` o `torch.nn.init.kaiming_normal_`. Con una buena inicialización y la normalización del capítulo 5, entrenar redes de decenas o cientos de capas dejó de ser una lotería.

> **En la práctica.** **La receta de Paula.** Para la red de dígitos, Paula fija una receta de partida y la anota en el repositorio del proyecto: inicialización de He, minilotes de 64, Adam con tasa 0,001 y un calendario de coseno con una época de calentamiento. Antes de cada experimento nuevo hace un barrido corto de la tasa (0,0003, 0,001, 0,003) de dos épocas y mira las curvas, no solo la cifra final. Simón Arce no pregunta por optimizadores; pregunta cuándo puede ver la red leyendo formularios. Bruno sí: con la receta, una época con los 60.000 dígitos tarda unos segundos en el servidor de la oficina, sin GPU. Lo que preocupa a Paula es otra cosa: con los 1.500 dígitos de la muestra, la red acierta 95,2 % de los de entrenamiento y 89,4 % de los de prueba. Esa diferencia es el tema del capítulo 5.

## La idea clave

Entrenar una red es bajar por su paisaje de pérdida a pasos. El gradiente dice hacia dónde; el optimizador decide cuánto y cómo. Los minilotes hacen que cada paso sea barato y aprovechan la GPU a cambio de un poco de ruido. El momento suma los pasos que apuntan igual y cancela los rebotes. AdaGrad, RMSProp y Adam le dan a cada peso su propio largo de paso. Los calendarios acortan los pasos al llegar, y el calentamiento los protege al salir. Una buena inicialización, Xavier para tanh y He para ReLU, hace que la señal y el gradiente crucen todas las capas. De todas las perillas, la tasa de aprendizaje es la que más cambia el resultado y la primera que se ajusta; Adam con 0,001 es el punto de partida razonable.

## Pruébate

### Pruébate

- **¿Qué diferencia hay entre una época y un paso, y cuántos pasos tiene una época con 1.500 ejemplos y minilotes de 32?**
  Respuesta: Una época es una pasada completa por los datos de entrenamiento; un paso es una actualización de los pesos. Con 1.500 ejemplos y minilotes de 32 hay 47 pasos por época (el último minilote es más chico).
- **Tu curva de pérdida sube y baja sin asentarse y la exactitud salta de una época a otra. ¿Qué cambiarías primero?**
  Respuesta: Bajar la tasa de aprendizaje, o agregar un calendario que la baje durante el entrenamiento: los pasos están cruzando el fondo del valle.
- **¿Por qué el momento ayuda en un valle alargado?**
  Respuesta: Porque la velocidad acumula los gradientes que apuntan siempre igual (a lo largo del valle) y cancela los que cambian de signo en cada paso (de pared a pared).
- **¿Por qué no se pueden comparar directamente una tasa de 0,001 en Adam y una de 0,1 en SGD?**
  Respuesta: Porque Adam divide cada paso por la raíz del promedio de los gradientes al cuadrado: cada peso se mueve más o menos η por paso sin importar el tamaño de su gradiente, mientras que en SGD el paso es η por el gradiente.
- **¿Para qué sirve el calentamiento al principio del entrenamiento?**
  Respuesta: Para no dar pasos grandes cuando los pesos son aleatorios, los gradientes son erráticos y los promedios de Adam todavía no se estabilizaron; un paso grande en ese momento puede hacer divergir la red.
- **¿Por qué la inicialización de He usa 2/n y no 1/n?**
  Respuesta: Porque ReLU pone en cero la mitad de las sumas y eso corta la varianza a la mitad en cada capa; el factor 2 lo compensa para que la señal mantenga su tamaño.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es el método de Newton, qué papel cumple la matriz hessiana y por qué casi no se usa para entrenar redes grandes?
   Pista: busca «Newton method Hessian deep learning cost».
2. ¿Qué es la «búsqueda de la tasa de aprendizaje» (*learning rate range test*) de Leslie Smith y qué es la «superconvergencia»?
   Pista: busca «Leslie Smith cyclical learning rates super-convergence».
3. ¿Qué optimizadores nuevos han aparecido después de Adam (por ejemplo Lion, Shampoo o Muon) y qué prometen?
   Pista: busca sus artículos en arXiv y fíjate en con qué modelos los probaron.
4. ¿Qué es el «tamaño de lote crítico» y por qué, a partir de cierto tamaño de minilote, duplicarlo ya no reduce a la mitad los pasos necesarios?
   Pista: busca «critical batch size gradient noise scale».
5. ¿Qué son los formatos float16 y bfloat16, y por qué el ε de Adam puede dar problemas cuando se entrena con poca precisión?
   Pista: busca «bfloat16 mixed precision Adam epsilon».

## Para saber más

### Para saber más

- [Deep Learning, capítulo 8: optimización](https://www.deeplearningbook.org/contents/optimization.html) · Goodfellow, Bengio y Courville: SGD, momento, métodos adaptativos e inicialización, con la matemática completa, en inglés
- [Why Momentum Really Works](https://distill.pub/2017/momentum/) · el artículo interactivo de Distill sobre el momento, en inglés
- [torch.optim](https://docs.pytorch.org/docs/stable/optim.html) · la documentación oficial de los optimizadores y calendarios de PyTorch, en inglés
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) · el artículo original de Kingma y Ba, en inglés
