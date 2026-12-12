---
titulo: "Retropropagación y grafos de cómputo"
curso: "Aprendizaje profundo"
posicion: "Capítulo 03 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/03-retropropagacion.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Retropropagación y grafos de cómputo

*Una red con 13.258 pesos tiene que saber, después de cada error, hacia dónde mover cada uno. La retropropagación lo calcula todo con un solo recorrido hacia atrás, aplicando la regla de la cadena nodo por nodo. Este capítulo la arma a mano, la compara con lo que hacen PyTorch y JAX, y muestra por qué el gradiente puede desaparecer en una red profunda.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/03-retropropagacion.html.

## El grafo de cómputo: cada operación es un nodo

Paula Medina ya sabe medir el error de la red: la entropía cruzada de los 500 dígitos de prueba es 0,125 con la red de referencia y 2,3 con una red sin entrenar. Lo que falta es el puente entre las dos. Bruno Salgado se lo preguntó sin rodeos: «Si la red se equivoca con un 4, ¿cómo sabe cuál de sus trece mil números tiene la culpa?».

La respuesta corta es la **pendiente**. Para cada peso, interesa saber cuánto cambiaría la pérdida si ese peso subiera un poquito: si la pérdida sube, conviene bajarlo; si baja, conviene subirlo. Ese número es la **derivada parcial** (*partial derivative*) de la pérdida respecto del peso, y el conjunto de las 13.258 derivadas es el **gradiente** (*gradient*). El capítulo 2 lo dejó dibujado como la pendiente del paisaje. Este capítulo explica cómo se calcula sin tener que probar peso por peso.

> **Imagínalo así.** Piensa en una línea de producción donde cada estación toma lo que le llega, le hace una sola cosa y lo pasa a la siguiente. Si el producto final sale mal, el inspector del final no revisa la fábrica entera de golpe: le dice a la última estación cuánto se desvió el resultado, esa estación calcula cuánto de la desviación es culpa de lo que recibió y se lo pasa a la anterior, y así hasta el principio. Cada estación solo necesita saber lo que hace ella.

El primer paso es ver la red como esa línea de producción. Un **grafo de cómputo** (*computational graph*) descompone un cálculo en operaciones elementales: cada **nodo** (*node*) es una operación (multiplicar, sumar, aplicar una sigmoide, tomar un logaritmo) y cada flecha lleva un número de una operación a la siguiente. La neurona del capítulo 1 se convierte en este grafo: dos multiplicaciones (píxel por peso), una suma con el sesgo, la sigmoide y la pérdida.

*Diagrama: **El grafo de cómputo de una neurona, adelante y atrás.** Entran dos píxeles (naranja) y tres parámetros (azul): los pesos w₁ y w₂ y el sesgo b. Los círculos son operaciones. Arriba de cada nodo, en azul, su valor en el pase hacia adelante: la suma da 0,4, la sigmoide 0,599 y la pérdida 0,513, porque la respuesta correcta es 1. Abajo, en ámbar, el gradiente: cuánto cambia la pérdida si ese nodo sube un poco. La flecha punteada recuerda que el gradiente se calcula de derecha a izquierda.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/03-retropropagacion.html#03-diagrama-1))

El grafo no es solo un dibujo: es la estructura de datos que usan las bibliotecas de redes neuronales. Una red de verdad tiene millones de nodos, pero cada uno sigue siendo una operación sencilla cuya derivada se conoce.

## La regla de la cadena, nodo por nodo

Cuando una cantidad depende de otra a través de pasos intermedios, la **regla de la cadena** (*chain rule*) dice que su derivada es el producto de las derivadas de cada paso. Si la pérdida $L$ depende de la activación $a$, que depende de la suma $z$, que depende del peso $w$, entonces:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} \cdot \frac{\partial z}{\partial w}
$$

> **Imagínalo así.** Conviertes 100 dólares a pesos y los pesos a euros. Si el dólar sube un 1 %, ¿cuánto cambian tus euros? Basta multiplicar las dos tasas de cambio: cuánto cambian los pesos por cada dólar, y cuántos euros por cada peso. Nadie necesita conocer el sistema financiero entero, solo cada tasa local. La regla de la cadena es eso: multiplicar las «tasas de cambio» de cada paso.

En el grafo, eso se traduce en una regla que cada nodo aplica por su cuenta. Al nodo le llega desde la derecha el gradiente de la pérdida respecto de su salida, el **gradiente que llega** (*upstream gradient*). El nodo lo multiplica por su **derivada local** (*local derivative*), la de su propia operación, y pasa el resultado hacia la izquierda, a cada una de sus entradas. Las operaciones de una red tienen derivadas locales muy simples:

| Nodo | Operación | Derivada local | Qué hace con el gradiente que llega |
|---|---|---|---|
| Suma | $z = u + v$ | 1 para cada entrada | Lo copia igual a todas sus entradas |
| Producto | $p = x \cdot w$ | respecto de $w$ es $x$; respecto de $x$ es $w$ | Lo multiplica por «el otro» factor |
| Sigmoide | $a = \sigma(z)$ | $a(1 - a)$, nunca más de 0,25 | Lo achica |
| ReLU | $a = \max(0, z)$ | 1 si $z > 0$; 0 si no | Lo deja pasar o lo corta |
| Logaritmo | $L = -\ln a$ | $-1/a$ | Lo agranda cuando $a$ es chica |

Con la neurona del diagrama: la pérdida es $-\ln a$, así que al nodo de la sigmoide le llega $-1/0{,}599 = -1{,}67$. La sigmoide lo multiplica por $a(1-a) = 0{,}240$ y pasa $-0{,}40$ a la suma. La suma copia $-0{,}40$ a sus tres entradas: los dos productos y el sesgo. El producto de arriba lo multiplica por el píxel $x_1 = 0{,}8$ para obtener el gradiente del peso: $\partial L / \partial w_1 = -0{,}32$. El signo negativo dice que subir $w_1$ baja la pérdida, que es lo que se quiere cuando la respuesta correcta es 1.

Hay un atajo que vale la pena notar. El producto de la derivada del logaritmo y la de la sigmoide da $-\tfrac{1}{a} \cdot a(1-a) = a - 1$, es decir, la probabilidad que dio la red menos la respuesta correcta. Lo mismo pasa con softmax y entropía cruzada: el gradiente que sale de la capa de salida es siempre $p - y$, «lo que dijo la red menos lo que debía decir». Es el número más natural posible, y es la razón por la que esa pareja se usa en casi todas las redes que clasifican.

> **Laboratorio interactivo: El gradiente que fluye hacia atrás: un grafo pequeño con los valores y las derivadas de cada nodo**
>
> Pulsa «Paso hacia adelante» hasta calcular la pérdida y después «Paso hacia atrás» hasta llegar a los pesos: en cada paso, la lectura explica la cuenta. Luego pulsa «Corregir los pesos» varias veces y mira cómo baja la pérdida. Prueba también con ReLU y un sesgo de −2: mira dónde se corta el gradiente.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/03-retropropagacion.html#03-lab-1

## El pase hacia adelante y el pase hacia atrás

En una red completa ocurre lo mismo, con matrices en lugar de números sueltos. Entrenar con un lote de ejemplos tiene dos fases:

1. **Pase hacia adelante** (*forward pass*): la entrada recorre la red capa por capa hasta la pérdida. En el camino, cada capa **guarda** lo que calculó, porque el regreso lo va a necesitar.
2. **Pase hacia atrás** (*backward pass*): el gradiente recorre el camino inverso, desde la pérdida hasta la primera capa. En cada capa salen dos cosas: el gradiente de sus pesos, que se usa para corregirlos, y el gradiente de su entrada, que sigue viaje hacia la capa anterior.

Este método para calcular todos los gradientes de una red con un solo recorrido hacia atrás se llama **retropropagación** (*backpropagation*, a menudo abreviado *backprop*).

*Diagrama: **Los dos pases en la red de referencia 196 → 64 → 10.** Arriba, de izquierda a derecha, el pase hacia adelante: los 196 píxeles, la suma ponderada de las 64 neuronas ocultas, su ReLU, los 10 puntajes y softmax. Abajo, de derecha a izquierda, el pase hacia atrás en ámbar: el error de la salida p − y, el gradiente de W₂ (640 números), el error que vuelve a la capa oculta pasando por los pesos y por la ReLU, y el gradiente de W₁ (12.544 números). Las líneas punteadas marcan los valores guardados del pase hacia adelante que el pase hacia atrás necesita.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/03-retropropagacion.html#03-diagrama-2))

Para la red de referencia, el pase hacia atrás son cuatro fórmulas. El error de la salida es $\delta_2 = p - y$. El gradiente de la matriz de salida es el producto de ese error por las activaciones ocultas que se guardaron: $\partial W_2 = \delta_2\, a_1^{\mathsf T}$. El error vuelve a la capa oculta a través de los mismos pesos, en sentido contrario, y pasa por la derivada de la ReLU, que lo deja pasar donde la neurona estaba encendida y lo anula donde estaba apagada: $\delta_1 = (W_2^{\mathsf T} \delta_2) \odot [z_1 > 0]$. Y el gradiente de la primera matriz es $\partial W_1 = \delta_1\, x^{\mathsf T}$. No hace falta memorizarlas; basta ver que son la regla de la cadena del laboratorio, escrita para todas las neuronas a la vez.

Dos consecuencias prácticas. La primera, el **costo**: el pase hacia atrás hace más o menos el doble de multiplicaciones que el de adelante, así que un paso de entrenamiento cuesta unas tres veces lo que cuesta usar la red. La segunda, la **memoria**: todas las activaciones del pase hacia adelante tienen que quedar guardadas hasta que vuelva el gradiente. Por eso entrenar una red grande necesita mucha más memoria que usarla, y por eso Bruno puede correr la red de referencia en el servidor del escáner aunque nunca la entrene allí.

### Práctica (en la terminal): Una red con retropropagación escrita a mano

Vas a programar los dos pases de una red 784 → 64 → 10 con numpy, comprobar que el gradiente es correcto y entrenarla con los 60.000 dígitos. Entra a `digitos` y activa el entorno:

```
# Windows
cd $HOME\digitos
.venv\Scripts\activate

# macOS y Linux
cd ~/digitos
source .venv/bin/activate
```

1. Guarda este programa como `red_a_mano.py`:

```
"""Una red densa 784-64-10 entrenada a mano con numpy: pase hacia adelante, retropropagación y SGD."""
import numpy as np

d = np.load("datos/mnist.npz")
X_ent = d["x_train"].reshape(-1, 784) / 255.0      # 60.000 x 784, valores de 0 a 1
X_pru = d["x_test"].reshape(-1, 784) / 255.0       # 10.000 x 784
y_ent, y_pru = d["y_train"], d["y_test"]
rng = np.random.default_rng(42)

# Pesos: inicialización de He para ReLU
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 64)); b1 = np.zeros(64)
W2 = rng.normal(0, np.sqrt(2 / 64), (64, 10));   b2 = np.zeros(10)

def adelante(X):
    z1 = X @ W1 + b1                 # suma ponderada de la capa oculta
    a1 = np.maximum(z1, 0)           # ReLU
    z2 = a1 @ W2 + b2                # puntajes de las 10 clases
    z2 = z2 - z2.max(axis=1, keepdims=True)
    p = np.exp(z2) / np.exp(z2).sum(axis=1, keepdims=True)   # softmax
    return z1, a1, p

def perdida(p, y):
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()   # entropía cruzada

def atras(X, y, z1, a1, p):
    n = len(y)
    dz2 = p.copy(); dz2[np.arange(n), y] -= 1; dz2 /= n      # softmax + entropía cruzada: p - y
    dW2 = a1.T @ dz2; db2 = dz2.sum(axis=0)
    da1 = dz2 @ W2.T                 # el error vuelve por los pesos W2
    dz1 = da1 * (z1 > 0)             # y pasa por la derivada de ReLU
    dW1 = X.T @ dz1; db1 = dz1.sum(axis=0)
    return dW1, db1, dW2, db2

# 1) Comprobación del gradiente: la derivada de la retropropagación frente a mover un peso un poquito
Xc, yc = X_ent[:20], y_ent[:20]
dW1, _, _, _ = atras(Xc, yc, *adelante(Xc))
i, j, h = 300, 5, 1e-5
W1[i, j] += h; mas = perdida(adelante(Xc)[2], yc)
W1[i, j] -= 2 * h; menos = perdida(adelante(Xc)[2], yc)
W1[i, j] += h
print(f"Gradiente de W1[{i},{j}]: retropropagación {dW1[i, j]:.6f} · diferencias finitas {(mas - menos) / (2 * h):.6f}")

# 2) Entrenamiento: 5 épocas de minilotes de 64 con SGD
print(f"Antes de entrenar: pérdida {perdida(adelante(X_pru)[2], y_pru):.3f}")
tasa, lote = 0.1, 64
for epoca in range(1, 6):
    orden = rng.permutation(len(X_ent))
    for k in range(0, len(orden), lote):
        idx = orden[k:k + lote]
        grads = atras(X_ent[idx], y_ent[idx], *adelante(X_ent[idx]))
        for P, g in zip((W1, b1, W2, b2), grads):
            P -= tasa * g
    p = adelante(X_pru)[2]
    print(f"Época {epoca}: pérdida en prueba {perdida(p, y_pru):.3f} · exactitud {(p.argmax(1) == y_pru).mean():.2%}")
```

2. Córrelo (tarda menos de un minuto en un portátil):

```
# Windows
python red_a_mano.py

# macOS y Linux
python3 red_a_mano.py
```

3. Mira la primera línea: los dos números del gradiente. Después sigue la exactitud época por época.

**Qué observar:** la retropropagación y las **diferencias finitas** (*finite differences*, mover el peso un poquito hacia arriba y hacia abajo y medir cuánto cambia la pérdida) dan el mismo número, 0,016679: los dos pases están bien programados. Esa comprobación se llama **verificación del gradiente** (*gradient check*) y conviene hacerla siempre que se escribe una retropropagación a mano. La pérdida empieza en 2,324 (casi ln 10) y la exactitud sube a 93,22 % en la primera época y a 96,46 % en la quinta. No es un camino recto: en la cuarta época baja un poco (94,91 %), porque cada paso usa solo 64 imágenes y el capítulo 4 explica ese ruido. Fíjate en `atras`: son las cuatro fórmulas del diagrama, con `p - y` al principio. Con otra versión de numpy, los decimales pueden cambiar un poco.

## Diferenciación automática: lo que hacen PyTorch y JAX por ti

Escribir la retropropagación a mano está bien para entenderla y mal para trabajar: cada cambio en la red obliga a rehacer las derivadas, y un error de signo no avisa, solo entrena peor. Hay tres formas de que una computadora calcule derivadas:

- **Diferencias finitas** (*numerical differentiation*): mover cada peso un poquito y medir. Es fácil, pero hace falta un pase hacia adelante por cada peso: 13.258 pases para un solo gradiente de la red de referencia, miles de millones para un modelo grande. Además es aproximada. Sirve para verificar, como en la práctica, no para entrenar.
- **Diferenciación simbólica** (*symbolic differentiation*): manipular la fórmula como en un curso de cálculo. Con redes profundas las expresiones crecen sin control.
- **Diferenciación automática** (*automatic differentiation*, *autodiff*): la biblioteca registra el grafo de cómputo mientras se calcula el pase hacia adelante, conoce la derivada local de cada operación y aplica la regla de la cadena hacia atrás. El resultado es exacto, y cuesta lo mismo que unos pocos pases hacia adelante, sin importar cuántos pesos haya. La retropropagación es el **modo inverso** (*reverse mode*) de la diferenciación automática aplicado a una red.

> **Imagínalo así.** Las diferencias finitas son como averiguar qué ingrediente arruinó la sopa cocinando una olla nueva por cada ingrediente cambiado. La diferenciación automática es tener anotada la receta paso a paso mientras cocinas, y después recorrerla al revés una sola vez.

Las bibliotecas de redes neuronales son, en el fondo, motores de diferenciación automática que corren sobre GPU. En **PyTorch**, cada tensor que lleva `requires_grad=True` anota las operaciones que lo usan, y una sola línea, `backward()`, recorre el grafo hacia atrás y deja el gradiente de cada parámetro en su atributo `.grad`. La neurona del laboratorio queda así:

```
import torch

x = torch.tensor([0.8, 0.2])                           # los dos píxeles
w = torch.tensor([1.5, -2.0], requires_grad=True)      # los pesos: PyTorch anota lo que pasa con ellos
b = torch.tensor(-0.4, requires_grad=True)
a = torch.sigmoid(w @ x + b)                           # pase hacia adelante: el grafo se arma solo
perdida = -torch.log(a)                                # la respuesta correcta es 1
perdida.backward()                                     # pase hacia atrás
print(w.grad, b.grad)                                  # tensor([-0.3210, -0.0803]) tensor(-0.4013)
```

Los números son los mismos del laboratorio. En **JAX**, la biblioteca de Google, la idea se expresa como una transformación de funciones: `jax.grad(f)` devuelve otra función que calcula el gradiente de `f`. TensorFlow tiene su propia versión. Las tres hacen la retropropagación de este capítulo, con todo lo que este capítulo explica por dentro. El capítulo 10 usa PyTorch de punta a punta; por ahora basta saber que `backward()` no tiene magia: es el recorrido hacia atrás del laboratorio, hecho por la computadora sobre un grafo de millones de nodos.

## Gradientes que se desvanecen y que explotan

La regla de la cadena multiplica. En una red de diez capas, el gradiente que llega a la primera es el producto de diez derivadas locales y diez matrices de pesos. Si esos factores tienden a ser menores que 1, el producto se achica capa tras capa; si tienden a ser mayores, crece sin control.

> **Imagínalo así.** Es el juego del teléfono descompuesto: un mensaje pasa de oreja en oreja por una fila de diez personas. Si cada una habla un poco más bajo que la anterior, al final de la fila no llega nada. Si cada una grita un poco más, al final el mensaje es un alarido que no se entiende. Para que llegue bien, cada persona tiene que repetirlo con el mismo volumen con que lo escuchó.

Con la sigmoide, el problema tiene números concretos: su derivada vale como mucho 0,25, y eso solo cuando la suma es cero. Diez capas sigmoides achican el gradiente, en el mejor caso, en un factor de $0{,}25^{10} \approx 0{,}000001$. Las primeras capas, las más cercanas a la imagen, reciben una señal de corrección millones de veces más débil que las últimas y prácticamente no aprenden. Es el **gradiente que se desvanece** (*vanishing gradient*). El caso contrario, cuando los pesos son grandes y cada capa agranda la señal, es el **gradiente que explota** (*exploding gradient*): los gradientes se vuelven enormes, un paso de entrenamiento lanza los pesos lejísimos y la pérdida se dispara o da «no es un número».

*Diagrama: **El gradiente que se desvanece.** A la izquierda, la sigmoide (azul) y su derivada (ámbar), que tiene un pico de 0,25 en el centro y se aplana en los extremos. A la derecha, el tamaño del gradiente que llega a los pesos de cada capa de una red con diez capas ocultas, medido con 256 dígitos de MNIST en escala logarítmica. Con sigmoide (ámbar), cae de 0,36 en la salida a 0,0000005 en la primera capa; con ReLU (verde), se mantiene entre 0,15 y 0,6 en todas.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/03-retropropagacion.html#03-diagrama-3))

> **Laboratorio interactivo: Apila capas sigmoides y mira cómo el gradiente se hace casi cero en las primeras**
>
> Las barras muestran el tamaño del gradiente que llega a los pesos de cada capa, calculado con 100 dígitos de la muestra. Empieza con dos capas sigmoides y súbelas de a una hasta doce. Después cambia a tanh y a ReLU. Para terminar, con ReLU, mueve la escala de los pesos iniciales a ×0,5 y a ×2.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/03-retropropagacion.html#03-lab-2

El laboratorio muestra que el problema no es solo de la sigmoide: con ReLU y pesos iniciales demasiado chicos, el gradiente se apaga en todas las capas; con pesos el doble de grandes que lo recomendado, explota. Las soluciones que usa hoy cualquier red profunda atacan ese producto por varios lados, y cada una tiene su capítulo:

- **Activaciones con pendiente 1**, como ReLU y sus parientes, en las capas ocultas (capítulo 1).
- **Inicializar bien los pesos**, con la escala justa para que la señal no crezca ni se apague al pasar por cada capa: las inicializaciones de Xavier y de He del capítulo 4. La «escala 1» del laboratorio es exactamente eso.
- **Normalizar** las activaciones dentro de la red, capa por capa (capítulo 5).
- **Conexiones residuales** (*residual connections*), atajos que le dan al gradiente un camino directo entre capas lejanas (capítulo 6).
- **Compuertas** que deciden qué recordar, en las redes recurrentes, donde el problema es todavía peor porque la misma capa se repite en cada paso de una secuencia (capítulo 7).

### Práctica (en la terminal): Mide el gradiente que se desvanece

Vas a construir una red de diez capas ocultas con sigmoide y otra con ReLU, hacer un pase hacia adelante y uno hacia atrás con 256 dígitos de MNIST, y medir el tamaño del gradiente en cada capa. Con el entorno activado y dentro de `digitos`:

1. Guarda este programa como `desvanece.py`:

```
"""El gradiente que se desvanece: 10 capas ocultas sigmoides frente a 10 capas ReLU."""
import numpy as np

d = np.load("datos/mnist.npz")
X, y = d["x_train"][:256].reshape(-1, 784) / 255, d["y_train"][:256]

def normas(activacion, capas=10, ancho=32, semilla=42):
    rng = np.random.default_rng(semilla)
    tam = [784] + [ancho] * capas + [10]
    escala = (lambda n: np.sqrt(2 / n)) if activacion == "relu" else (lambda n: np.sqrt(1 / n))
    W = [rng.normal(0, escala(n), (n, m)) for n, m in zip(tam[:-1], tam[1:])]
    f = {"sigmoide": lambda z: 1 / (1 + np.exp(-z)), "relu": lambda z: np.maximum(z, 0)}[activacion]
    df = {"sigmoide": lambda a: a * (1 - a), "relu": lambda a: (a > 0).astype(float)}[activacion]
    A = [X]                                   # pase hacia adelante, guardando cada activación
    for Wl in W[:-1]:
        A.append(f(A[-1] @ Wl))
    z = A[-1] @ W[-1]
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    delta = p.copy(); delta[np.arange(len(y)), y] -= 1; delta /= len(y)   # softmax + entropía cruzada
    resultado = []
    for l in range(len(W) - 1, -1, -1):       # pase hacia atrás
        resultado.append(np.linalg.norm(A[l].T @ delta))          # tamaño del gradiente de W[l]
        if l:
            delta = (delta @ W[l].T) * df(A[l])
    return resultado[::-1]                    # de la primera capa a la última

for act in ["sigmoide", "relu"]:
    n = normas(act)
    print(f"\n{act}: tamaño del gradiente de cada capa (1 = la más cercana a la entrada)")
    for i, v in enumerate(n, 1):
        print(f"  capa {i:2}: {v:.2e} " + "#" * max(0, int(np.log10(v) + 9)))
    print(f"  la primera capa recibe {n[0] / n[-1]:.1e} veces el gradiente de la última")
```

2. Córrelo:

```
# Windows
python desvanece.py

# macOS y Linux
python3 desvanece.py
```

3. Cambia `capas=10` por `capas=3` en la definición de `normas` y vuelve a correrlo.

**Qué observar:** cada número es el tamaño (la norma) del gradiente de una matriz de pesos, de la primera capa oculta (capa 1) a la de salida (capa 11), y los signos `#` lo dibujan en escala logarítmica: un `#` menos es diez veces menos. Con sigmoide, el gradiente cae de 0,364 en la salida a 0,000000526 en la primera capa: la primera recibe 1,4 × 10⁻⁶ veces el gradiente de la última, una millonésima. Con ReLU, todas las capas reciben entre 0,15 y 0,58. Con tres capas ocultas, la sigmoide todavía funciona: la primera capa recibe 3,4 × 10⁻² veces el gradiente de la salida, unas 30 veces menos, no un millón. La notación `5.26e-07` significa 5,26 × 10⁻⁷. Los valores pueden variar un poco con otra versión de numpy.

## Historia: de Rumelhart, Hinton y Williams (1986) a las GPU

La idea de la retropropagación se descubrió varias veces. En 1970, el finlandés Seppo Linnainmaa describió en su tesis de maestría el modo inverso de la diferenciación automática para cualquier cálculo hecho de operaciones simples. En 1974, Paul Werbos propuso en su tesis doctoral aplicarlo a redes neuronales. Pero la idea no se difundió hasta 1986, cuando David Rumelhart, Geoffrey Hinton y Ronald Williams publicaron en la revista *Nature* un artículo de cuatro páginas, «Learning representations by back-propagating errors», que mostraba algo más que una técnica de cálculo: las capas ocultas entrenadas así aprendían por sí solas representaciones útiles de los datos. Era la respuesta a Minsky y Papert: ahora sí había forma de entrenar las capas intermedias.

En 1989, Yann LeCun y su equipo en los laboratorios Bell entrenaron con retropropagación una red que leía códigos postales escritos a mano; de esa línea de trabajo salieron LeNet y MNIST. Pero en los años noventa las redes profundas tropezaron con dos límites. Uno era teórico: en 1991, Sepp Hochreiter analizó en su tesis el gradiente que se desvanece, y en 1994 Yoshua Bengio y sus colegas lo confirmaron para las redes recurrentes. El otro era práctico: las computadoras eran lentas y los datos, pocos. Durante una década, otros métodos como las máquinas de vectores de soporte ganaban en casi todo.

*Diagrama: **De una neurona a las GPU.** Una línea de tiempo de 1958 a 2018 con los hitos de este capítulo y del anterior: el perceptrón y el libro que mostró sus límites, el modo inverso de Linnainmaa y la tesis de Werbos, el artículo de 1986, las redes de LeCun para códigos postales y MNIST, el diagnóstico del gradiente que se desvanece, las redes profundas de 2006, el salto a las GPU, ReLU y la buena inicialización, AlexNet en 2012 y las bibliotecas que hoy hacen la retropropagación por ti.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/03-retropropagacion.html#03-diagrama-4))

El regreso llegó por tres caminos a la vez. En 2006, Hinton y sus colegas mostraron una forma de inicializar redes profundas entrenando una capa por vez, y el término «aprendizaje profundo» empezó a circular. En 2009, Rajat Raina, Anand Madhavan y Andrew Ng mostraron que las **GPU** (*Graphics Processing Unit*, unidad de procesamiento gráfico), los chips de las tarjetas de video, entrenaban redes decenas de veces más rápido que un procesador común, porque hacen miles de multiplicaciones en paralelo. Y entre 2010 y 2011 se difundieron la ReLU y las inicializaciones que mantienen el gradiente con vida.

> **Un caso real.** En 2012, AlexNet, una red convolucional de Alex Krizhevsky, Ilya Sutskever y Geoffrey Hinton, se presentó al concurso ImageNet, que pedía clasificar fotos en mil categorías. Usaba ReLU, se entrenó durante unos cinco o seis días en dos tarjetas gráficas de consumo y cometió un error del 15,3 % en la medida principal del concurso (que la respuesta correcta estuviera entre las cinco primeras), frente al 26,2 % del segundo lugar. Ese salto convenció a buena parte del campo de un día para otro. La retropropagación era la misma de 1986; lo nuevo eran los datos, las GPU y los trucos contra el gradiente que se desvanece. El capítulo 6 vuelve sobre esta red.

Después vinieron las bibliotecas que convirtieron la diferenciación automática en una herramienta de todos los días: Theano a fines de los 2000, TensorFlow en 2015, PyTorch en 2016 y 2017, JAX en 2018. Gracias a ellas, Paula no tendrá que volver a escribir una retropropagación a mano. Pero cuando una red no aprenda, va a saber dónde mirar: en el gradiente que llega a cada capa.

> **En la práctica.** **La respuesta a Bruno.** Paula volvió a la pregunta de Bruno con la práctica corriendo en su portátil: el pase hacia atrás reparte la culpa de cada error entre todos los pesos con un solo recorrido, y la verificación del gradiente demuestra que el reparto es exacto. Bruno sacó dos conclusiones para su servidor. Entrenar cuesta unas tres veces lo que cuesta clasificar y necesita guardar las activaciones de cada capa, así que el entrenamiento irá en otra máquina, con GPU si hace falta, y el servidor del escáner solo recibirá los pesos ya entrenados. Y si algún día la red crece a decenas de capas, habrá que vigilar el gradiente de las primeras. Simón solo preguntó cuánto falta para mejorar el 96 %. Paula le contestó que el gradiente dice hacia dónde ir, pero no qué tan largo dar cada paso: ese es el siguiente problema.

## La idea clave

Una red es un grafo de cómputo: una cadena de operaciones simples, cada una con una derivada local conocida. La retropropagación recorre ese grafo hacia atrás desde la pérdida y, en cada nodo, multiplica el gradiente que llega por la derivada local: es la regla de la cadena aplicada nodo por nodo. Así se obtiene el gradiente de todos los pesos con un solo recorrido, a un costo de unas pocas veces el pase hacia adelante. Las bibliotecas como PyTorch y JAX lo hacen solas con la diferenciación automática. Como el gradiente es un producto de muchos factores, en redes profundas puede desvanecerse o explotar, y buena parte del diseño moderno de redes existe para evitarlo. Retropropagación: calcular todos los gradientes con un solo recorrido hacia atrás.

## Pruébate

### Pruébate

- **En el pase hacia atrás, ¿qué hace un nodo de suma con el gradiente que le llega? ¿Y un nodo de producto?**
  Respuesta: La suma lo copia igual a todas sus entradas, porque su derivada local es 1. El producto lo multiplica por el otro factor: el gradiente de un peso es el gradiente que llega por la entrada que multiplicaba a ese peso.
- **¿Por qué no se calcula el gradiente con diferencias finitas, moviendo cada peso un poquito?**
  Respuesta: Porque haría falta un pase hacia adelante por cada peso: 13.258 para la red de referencia y miles de millones para un modelo grande. Además es aproximado. La retropropagación da todos los gradientes exactos con un solo recorrido hacia atrás.
- **Con softmax y entropía cruzada, ¿cuánto vale el gradiente que sale de la capa de salida?**
  Respuesta: p − y: la probabilidad que dio la red para cada clase menos la respuesta correcta (1 para la clase correcta, 0 para las demás).
- **¿Por qué hay que guardar las activaciones del pase hacia adelante?**
  Respuesta: Porque el pase hacia atrás las necesita: el gradiente de cada matriz de pesos es el error que llega multiplicado por las activaciones que entraron a esa capa, y las derivadas de ReLU o sigmoide dependen de esos valores.
- **¿Por qué diez capas sigmoides apenas entrenan sus primeras capas?**
  Respuesta: Porque el gradiente se multiplica por la derivada de la sigmoide en cada capa, y esa derivada vale como mucho 0,25: con diez capas, la señal que llega a las primeras puede ser millones de veces más débil que en las últimas.
- **¿Qué hace `perdida.backward()` en PyTorch?**
  Respuesta: Recorre hacia atrás el grafo de cómputo que PyTorch anotó durante el pase hacia adelante, aplica la regla de la cadena en cada operación y deja el gradiente de cada parámetro en su atributo `.grad`.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es una matriz jacobiana y cómo se escribe con ella la regla de la cadena cuando hay muchas variables?
   Pista: busca «matriz jacobiana regla de la cadena».
2. ¿Qué es el *gradient checkpointing* (rematerialización) y cómo permite entrenar redes que no caben en la memoria?
   Pista: busca «gradient checkpointing memory trade-off».
3. ¿Qué diferencia hay entre un grafo de cómputo estático, como el de las primeras versiones de TensorFlow, y uno dinámico, como el de PyTorch?
   Pista: busca «define-and-run vs define-by-run».
4. ¿Qué son los núcleos tensoriales (*tensor cores*) de las GPU modernas y qué operación aceleran exactamente?
   Pista: busca «tensor cores matrix multiply-accumulate».
5. ¿Qué es una «neurona ReLU muerta» y cómo se detecta en una red entrenada?
   Pista: busca «dying ReLU problem».

## Para saber más

### Para saber más

- [Learning representations by back-propagating errors](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf) · el artículo original de 1986 en Nature, cuatro páginas, en inglés
- [Backpropagation, intuitions](https://cs231n.github.io/optimization-2/) · las notas del curso CS231n de Stanford, con grafos de cómputo y compuertas, en inglés
- [How the backpropagation algorithm works](http://neuralnetworksanddeeplearning.com/chap2.html) · el capítulo 2 del libro de Michael Nielsen, con las cuatro ecuaciones de la retropropagación, en inglés
- [A gentle introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) · el tutorial oficial de diferenciación automática en PyTorch, en inglés
