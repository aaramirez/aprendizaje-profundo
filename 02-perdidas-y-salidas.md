---
titulo: "Medir el error: salidas y funciones de pérdida"
curso: "Aprendizaje profundo"
posicion: "Capítulo 02 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/02-perdidas-y-salidas.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Medir el error: salidas y funciones de pérdida

*Para corregirse, una red necesita saber qué tan mal lo hizo, en un solo número. Este capítulo muestra qué devuelve la red según la tarea, cómo softmax convierte puntajes en probabilidades y por qué la entropía cruzada castiga sin piedad a la red que se equivoca muy segura.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/02-perdidas-y-salidas.html.

## La salida según la tarea: un número, una probabilidad o una distribución

Simón Arce no pregunta por neuronas. Pregunta lo que pregunta siempre: «¿cuántos errores van a llegar a la base de datos?». Para contestarle, Paula Medina necesita dos cosas que el capítulo 1 dejó pendientes. La primera, que la red no diga solo «es un 4», sino **qué tan segura está**: así las casillas dudosas pueden ir a Rosa Duarte y a su equipo. La segunda, una forma de medir el error de la red con un número, porque sin ese número no hay nada que corregir.

La primera decisión es qué devuelve la última capa. Las capas ocultas son las mismas para cualquier problema; lo que cambia según la tarea es la **capa de salida** (*output layer*) y la forma de medir el error.

> **Imagínalo así.** Un mismo médico puede dar tres tipos de respuesta. «Tiene 38,5 grados de fiebre» es un número. «Hay un 80 % de probabilidad de que sea gripe» es una probabilidad para una pregunta de sí o no. «Gripe 70 %, resfrío 25 %, otra cosa 5 %» es una distribución entre varias opciones. El examen que hace es parecido; lo que cambia es cómo entrega el resultado y, por eso, cómo se juzga si acertó.

| Tarea | Ejemplo en la oficina | Última capa | Qué devuelve | Pérdida |
|---|---|---|---|---|
| **Regresión** (*regression*) | ¿Cuántos grados está inclinado el escaneo? | 1 neurona sin activación | un número cualquiera | error cuadrático medio |
| **Clasificación binaria** (*binary classification*) | ¿La casilla está escrita o vacía? | 1 neurona sigmoide | una probabilidad entre 0 y 1 | entropía cruzada binaria |
| **Clasificación multiclase** (*multiclass classification*) | ¿Qué dígito hay en la casilla? | 10 neuronas y softmax | 10 probabilidades que suman 1 | entropía cruzada |
| **Multietiqueta** (*multi-label*) | ¿Tiene tachón? ¿Se sale de la casilla? | 1 sigmoide por pregunta | una probabilidad por pregunta, independientes | entropía cruzada binaria en cada una |

*Diagrama: **La salida según la tarea.** Tres columnas con las mismas capas ocultas (azul) y una salida distinta (rosa). A la izquierda, regresión: una neurona sin activación devuelve un número, la inclinación del escaneo, y se juzga con el error cuadrático medio. Al centro, una decisión de sí o no: una neurona sigmoide devuelve la probabilidad de que la casilla esté escrita. A la derecha, diez neuronas con softmax reparten la probabilidad entre los diez dígitos. Abajo, el caso multietiqueta: varias sigmoides independientes.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/02-perdidas-y-salidas.html#02-diagrama-1))

La neurona de salida de una regresión no lleva activación (o, dicho de otro modo, lleva la **activación lineal**, *linear activation*, que deja pasar la suma tal cual): si llevara una sigmoide, nunca podría responder 3,2 grados. La de una clasificación binaria lleva la sigmoide del capítulo 1, que aplasta cualquier suma en un número entre 0 y 1 que se lee como la probabilidad del «sí». Para diez clases hace falta algo más: diez números positivos que sumen 1. Eso lo hace softmax.

## Softmax: de puntajes a probabilidades

Las diez neuronas de salida de la red de referencia calculan diez sumas ponderadas, una por dígito. Esos números se llaman **puntajes** o ***logits***: pueden ser negativos, positivos, grandes o chicos, y no suman nada en particular. Un puntaje alto significa «este dígito me parece probable», pero −3,1 o 1,7 no son probabilidades.

> **Imagínalo así.** Piensa en un jurado que da puntajes a diez concursantes, sin escala fija: uno pone 1,7, otro −3. Para repartir un premio de 100 en proporción, primero hay que volver todos los puntajes positivos y después dividir cada uno por el total. Softmax hace eso, con un detalle: antes de repartir, exagera las diferencias, de modo que quien va adelante se lleva mucho más que el resto.

La función **softmax** toma los puntajes $z_1, \dots, z_K$ y devuelve:

$$
p_k = \frac{e^{z_k}}{e^{z_1} + e^{z_2} + \dots + e^{z_K}}
$$

Cada puntaje pasa por la exponencial, que lo vuelve positivo y agranda las diferencias, y después se divide por la suma de todos. Las propiedades que importan:

- Todas las $p_k$ están entre 0 y 1 y suman 1: es una **distribución de probabilidad** (*probability distribution*).
- El orden se respeta: el puntaje más alto se lleva la probabilidad más alta.
- Sumar el mismo número a todos los puntajes no cambia nada, porque ese factor se cancela al dividir. Solo importan las diferencias.
- Es una versión «suave» de elegir el máximo (de ahí el nombre): en lugar de darle todo al ganador, reparte según la ventaja de cada uno.

Un ejemplo real de la red de referencia. Un 4 de la muestra, con el trazo de arriba casi cerrado, recibe 1,70 puntos para el 9 y 1,62 para el 4. Los otros ocho dígitos tienen puntajes de −3 o menos. Tras la exponencial, el 9 vale 5,456 y el 4 vale 5,054; los demás juntos, 0,114. La suma es 10,624, y las probabilidades quedan en 51,4 % para el 9 y 47,6 % para el 4. La red elige el 9, por muy poco, y se equivoca.

*Diagrama: **Softmax y entropía cruzada, paso a paso.** A la izquierda, el 4 de la muestra que la red casi confunde con un 9. En las columnas, los cuatro pasos: los puntajes que calcula la red, su exponencial, la división por la suma (10,624) y, abajo, la pérdida: como la casilla es un 4, solo importa la probabilidad del 4, 0,476, y la entropía cruzada es −ln(0,476) = 0,743. La fila verde es la clase correcta.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/02-perdidas-y-salidas.html#02-diagrama-2))

Hay un detalle de programación que conviene conocer. Si un puntaje vale 1.000, $e^{1000}$ no cabe en una computadora: es infinito, y la división da «no es un número». Como sumar una constante no cambia el resultado, los programas restan primero el puntaje más grande: el máximo pasa a valer cero y ninguna exponencial se desborda. Todas las bibliotecas lo hacen por dentro, y la práctica de este capítulo lo muestra.

> **Laboratorio interactivo: Mueve los puntajes de tres clases y mira las probabilidades de softmax y la entropía cruzada**
>
> Los tres deslizadores son los puntajes que la red da al 4, al 9 y al 7; empiezan como en la casilla del ejemplo. Elige cuál es la respuesta correcta y mueve los puntajes: mira cómo cambian las probabilidades y cuánto castiga cada pérdida. Prueba a poner el 9 muy alto cuando la casilla es un 4, y pulsa «Sumar 1 a los tres puntajes».
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/02-perdidas-y-salidas.html#02-lab-1

Softmax también puede llevar una **temperatura** (*temperature*): dividir todos los puntajes por un número antes de aplicarla. Una temperatura alta empareja las probabilidades y una baja las vuelve más extremas. Los modelos de lenguaje la usan para elegir palabras con más o menos variedad; eso se explica en [Modelos de IA](https://aaramirez.github.io/modelos-de-ia/temario.html).

## Error cuadrático medio para regresión

Para una regresión, el error de cada ejemplo es la diferencia entre lo que dice la red, $\hat{y}$, y el valor real, $y$. El **error cuadrático medio** (*mean squared error*, MSE; en español, ECM) eleva cada diferencia al cuadrado y promedia:

$$
\text{ECM} = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2
$$

Bruno Salgado quiere que el sistema estime cuántos grados está inclinado cada formulario escaneado, para enderezarlo antes de recortar las casillas. Si con cuatro formularios la red se equivoca por 0,7, −1,2, 0,3 y 3,0 grados, el ECM es (0,49 + 1,44 + 0,09 + 9,00) / 4 = 2,76 grados al cuadrado. El cuadrado hace dos cosas: borra el signo (equivocarse por arriba o por abajo cuesta igual) y castiga mucho más los errores grandes que los chicos. El error de 3 grados aporta 9 de los 11,02 puntos de la suma: él solo decide el resultado.

Eso puede ser bueno o malo. Si un formulario muy torcido es un problema serio, conviene que la pérdida lo note. Si es un dato raro, una hoja mal puesta en el escáner, el ECM le dará demasiada importancia. La alternativa es el **error absoluto medio** (*mean absolute error*, MAE), que promedia las diferencias sin elevarlas al cuadrado: aquí daría 1,3 grados, y el error de 3 grados pesaría proporcionalmente, no al cuadrado. Las unidades también cambian: el ECM está en grados al cuadrado, y su raíz (la **raíz del ECM**, *root mean squared error*, RMSE) vuelve a grados. Las métricas de regresión se tratan a fondo en [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html).

## Entropía cruzada para clasificación, y por qué castiga la confianza equivocada

Para clasificar, la red entrega una distribución y la respuesta correcta es una sola clase. La **entropía cruzada** (*cross-entropy*) mira solamente la probabilidad que la red le dio a la clase correcta, $p_{\text{correcta}}$, y calcula:

$$
\text{pérdida} = -\ln\, p_{\text{correcta}}
$$

El logaritmo natural de un número entre 0 y 1 es negativo, y el signo menos lo vuelve positivo. Si la red le dio 0,99 a la clase correcta, la pérdida es 0,01: casi nada. Con 0,5 es 0,693. Con 0,1, 2,303. Con 0,01, 4,605. Y si la red le dio 0,001 porque estaba segurísima de otra cosa, 6,908. Cuando $p_{\text{correcta}}$ se acerca a cero, la pérdida crece sin límite.

> **Imagínalo así.** Imagina un concurso donde apuestas fichas a cada respuesta posible y pierdes según lo poco que apostaste a la correcta. Repartir las fichas cuando dudas te cuesta un poco. Apostar todo a una respuesta equivocada te deja en la ruina. La entropía cruzada premia a quien sabe cuánto sabe y castiga sobre todo al que está muy seguro y se equivoca.

Para una decisión de sí o no con una sola sigmoide, la fórmula se escribe para los dos casos: la **entropía cruzada binaria** (*binary cross-entropy*) es $-[\,y \ln p + (1-y)\ln(1-p)\,]$, donde $y$ vale 1 o 0. Si la casilla está escrita ($y = 1$) cuenta $-\ln p$; si está vacía, $-\ln(1-p)$. Es la misma idea: lo que importa es la probabilidad que la red le dio a lo que de verdad pasó. Entrenar minimizando la entropía cruzada es lo mismo que buscar los pesos que hacen más probables los datos observados, que es el principio de **máxima verosimilitud** (*maximum likelihood*) que viste en la regresión logística.

¿Por qué no usar el error cuadrático también para clasificar? Se puede: se compara la distribución de la red con un vector que tiene 1 en la clase correcta y 0 en las demás. El problema está en los errores graves. Con diez clases, una red que le da 0,1 a la clase correcta tiene un ECM de 0,090; si le da 0,001, el ECM es 0,111. La pérdida casi no se mueve, y la red no recibe la señal de que está muy equivocada. La entropía cruzada, en cambio, sube de 2,3 a 6,9. Además, el capítulo 3 muestra que con softmax y entropía cruzada la corrección que vuelve desde la salida es simplemente la diferencia entre lo que dijo la red y lo correcto, sin factores que la achiquen.

*Diagrama: **Cuánto castiga cada pérdida.** El eje horizontal es la probabilidad que la red le da a la clase correcta; el vertical, la pérdida de ese ejemplo. La curva rosa es la entropía cruzada: casi cero a la derecha y disparada hacia la izquierda, donde la red está segura y equivocada. La línea gris punteada es el error cuadrático medio con diez clases: casi plana. La tabla de la derecha da los valores para cinco casos.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/02-perdidas-y-salidas.html#02-diagrama-3))

Hay un número que conviene recordar: una red que no sabe nada y reparte la probabilidad por igual entre diez clases le da 0,1 a la correcta, y su pérdida es $-\ln 0{,}1 = \ln 10 = 2{,}303$. Por eso la entropía cruzada de una red recién creada ronda 2,3, y cualquier valor por debajo indica que algo aprendió. La red de referencia, entrenada, tiene una pérdida media de 0,125 en los 500 dígitos de prueba de la muestra.

### Práctica (en la terminal): Softmax, entropía cruzada y error cuadrático, con números

Vas a calcular softmax de forma ingenua y de forma estable, comparar el castigo de las dos pérdidas y medir la pérdida de una red sin entrenar. Entra a `digitos` y activa el entorno:

```
# Windows
cd $HOME\digitos
.venv\Scripts\activate

# macOS y Linux
cd ~/digitos
source .venv/bin/activate
```

1. Guarda este programa como `perdidas.py`:

```
"""Softmax, entropía cruzada y error cuadrático medio, con números."""
import numpy as np

def softmax_ingenua(z):
    e = np.exp(z)
    return e / e.sum()

def softmax(z):
    e = np.exp(z - z.max())          # restar el máximo no cambia el resultado y evita desbordes
    return e / e.sum()

z = np.array([2.0, 1.0, 0.1])
print("Puntajes", z, "→ probabilidades", softmax(z).round(3), "suman", softmax(z).sum())
print("Los mismos puntajes + 100:", softmax(z + 100).round(3))
grande = np.array([1000.0, 999.0, 998.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("Softmax ingenua con puntajes de 1000:", softmax_ingenua(grande))
print("Softmax estable con puntajes de 1000:", softmax(grande).round(3))

print("\nCastigo de cada pérdida según la probabilidad que la red le dio a la clase correcta:")
print("  p correcta   entropía cruzada   error cuadrático (10 clases)")
for p in [0.99, 0.9, 0.5, 0.1, 0.01, 0.001]:
    resto = (1 - p) / 9
    ecm = ((1 - p) ** 2 + 9 * resto ** 2) / 10     # objetivo [0,…,1,…,0]; la red reparte el resto por igual
    print(f"  {p:10.3f}   {-np.log(p):16.3f}   {ecm:10.4f}")

# Una red 784-64-10 sin entrenar: ¿cuánto vale su pérdida?
d = np.load("datos/mnist.npz")
X, y = d["x_test"].reshape(-1, 784) / 255, d["y_test"]
rng = np.random.default_rng(42)
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 64)); W2 = rng.normal(0, np.sqrt(2 / 64), (64, 10))
Z = np.maximum(X @ W1, 0) @ W2
P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
print(f"\nRed sin entrenar: entropía cruzada media {-np.log(P[np.arange(len(y)), y]).mean():.3f}"
      f" · ln(10) = {np.log(10):.3f} · exactitud {(P.argmax(1) == y).mean():.1%}")
print("Probabilidades para la primera imagen (un", y[0], "):", P[0].round(3))
```

2. Córrelo:

```
# Windows
python perdidas.py

# macOS y Linux
python3 perdidas.py
```

3. Compara la columna de la entropía cruzada con la del error cuadrático entre 0,1 y 0,001.

**Qué observar:** los puntajes 2, 1 y 0,1 dan 0,659, 0,242 y 0,099, y sumarles 100 no cambia nada. La softmax ingenua con puntajes de 1.000 devuelve `nan` (no es un número) porque $e^{1000}$ se desborda; la estable da 0,665, 0,245 y 0,09. En la tabla, la entropía cruzada pasa de 2,303 a 6,908 entre 0,1 y 0,001, mientras el error cuadrático apenas va de 0,090 a 0,111. La red sin entrenar tiene una pérdida de 2,324, muy cerca de ln 10 = 2,303: reparte la probabilidad casi por igual (entre 0,05 y 0,17 en la primera imagen) y acierta el 8,8 %. Con otra versión de numpy, las cifras de la red pueden variar en el último decimal.

## La pérdida como un paisaje sobre los pesos

Hasta aquí, la pérdida de un ejemplo. Para entrenar se usa la **pérdida media** sobre muchos ejemplos, y eso la convierte en una función de los pesos: para cada combinación de los 13.258 parámetros de la red hay una pérdida. Cambiar un peso cambia lo que la red responde y, con eso, cuánto se equivoca. Esa función se llama **función de pérdida** o **función de costo** (*loss function*, *cost function*), y entrenar es buscar los pesos donde vale lo menos posible.

> **Imagínalo así.** Imagina un terreno de montañas en medio de la niebla. Tu posición son los pesos de la red; la altura del suelo, la pérdida. Quieres llegar al fondo de un valle, pero no ves más allá de tus pies. Lo único que puedes hacer es tantear hacia dónde baja el suelo y dar un paso en esa dirección. Eso es entrenar una red: el capítulo 3 explica cómo se siente la pendiente y el capítulo 4, cómo se dan los pasos.

Un paisaje con 13.258 direcciones no se puede dibujar. Uno con dos, sí. El laboratorio usa una red mínima con dos pesos: una neurona oculta tanh con peso $w_1$ y una neurona de salida sigmoide con peso $w_2$, sin sesgos. La entrada es un solo número por imagen, la tinta en el «techo» del dígito (la zona donde un 9 cierra su círculo y un 4 abierto deja un hueco), y la tarea es separar los 300 cuatros y nueves de entrenamiento de la muestra. Para cada par de pesos se calcula la entropía cruzada media: esa es la altura.

> **Laboratorio interactivo: El paisaje de pérdida de una red con dos pesos, en 3D**
>
> Arrastra el paisaje para girarlo y toca el mapa de la derecha para mover los pesos. Visita los puntos A, B, C y D, y en cada uno pulsa «Bajar por la pendiente»: el punto da pasos cuesta abajo y deja un rastro ámbar. Compara los aciertos y la pérdida de A y de B, y mira en qué valle termina cada uno.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/02-perdidas-y-salidas.html#02-lab-2

El paisaje enseña cuatro cosas que valen para redes de cualquier tamaño:

- **No es un tazón.** El paisaje de una regresión lineal o logística tiene un solo fondo, como un tazón: se dice que es **convexo** (*convex*). El de una red no lo es: tiene valles separados, mesetas y **puntos de silla** (*saddle points*), lugares que bajan en una dirección y suben en otra. El centro, con los dos pesos en cero, es uno: la red responde 0,5 a todo, la pérdida es ln 2 = 0,693 y la pendiente vale cero. Desde C, muy cerca del centro, el punto se queda casi quieto una veintena de pasos antes de caer.
- **Hay más de una solución igual de buena.** Cambiar el signo de los dos pesos da exactamente la misma red, porque la tanh es simétrica. Por eso hay dos valles idénticos en esquinas opuestas, con la misma pérdida mínima, 0,338: A termina en uno y C en el otro. En una red grande hay muchísimas simetrías así: intercambiar dos neuronas ocultas, con sus pesos, no cambia nada.
- **Hay zonas donde casi no se avanza.** En B los dos pesos son grandes y la tanh está **saturada** (*saturated*): ya responde casi −1 o 1, y mover $w_1$ no cambia nada. El descenso corrige rápido $w_2$, pero después de 300 pasos $w_1$ apenas bajó de 6 a 4,9 y la pérdida sigue en 0,364. El capítulo 3 muestra que este frenazo, multiplicado capa tras capa, es el gran problema de las redes profundas.
- **El punto de partida decide adónde se llega.** Desde D, con los pesos al revés, la red se equivoca en el 87 % de los casos y la pérdida es 3,17, pero la pendiente es tan fuerte que en pocos pasos cruza al valle. A y C, que empiezan cerca, terminan en valles distintos. El capítulo 4 muestra cómo se eligen los pesos iniciales para empezar en un buen lugar.

## Pérdida frente a métrica: lo que se optimiza y lo que se reporta

Si lo que le importa a Simón es cuántas casillas se leen bien, ¿por qué no entrenar directamente para maximizar la exactitud? Porque la exactitud no sirve para bajar por el paisaje. Mover un peso un poquito casi nunca cambia qué dígito elige la red en alguna casilla, así que la exactitud queda igual: el terreno es plano en casi todas partes y salta de golpe cuando una casilla cambia de respuesta. Sin pendiente no hay dirección. La entropía cruzada, en cambio, cambia suavemente con cada peso, porque no mira solo si la red acertó, sino con qué probabilidad.

Por eso se distingue entre la **pérdida** (*loss*), el número suave que el entrenamiento minimiza, y la **métrica** (*metric*), el número que se reporta y que le importa al negocio: la exactitud, cuántos errores llegan a la base, cuántas casillas se cargan solas. Se optimiza una y se informa la otra. Las dos suelen moverse juntas, pero no siempre. En el paisaje, los puntos A y B aciertan lo mismo, 87 % de los cuatros y nueves, y B tiene una pérdida mucho mayor (0,66 frente a 0,49): en B la red está tan segura que los dígitos que confunde le cuestan carísimo. Lo contrario también pasa: durante un entrenamiento largo la pérdida de validación puede empezar a subir mientras la exactitud sigue igual, porque la red se vuelve demasiado segura de sus errores; el capítulo 5 vuelve sobre esa señal.

La probabilidad que entrega la red sirve además para decidir. Si la red solo carga sola una casilla cuando su probabilidad más alta pasa de un **umbral** (*threshold*), y manda las demás a una persona, se puede elegir cuánto trabajo hace la red y cuántos errores se aceptan. Para que eso funcione, la confianza tiene que ser honesta: una red está **calibrada** (*calibrated*) cuando, de las casillas en que dice 90 %, acierta más o menos el 90 %. La calibración y las métricas de clasificación se tratan en [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html).

> **Laboratorio interactivo: El umbral de confianza: cuántas casillas lee sola la red y cuántas pasan a una persona**
>
> La red de referencia clasifica los 500 dígitos de prueba de la muestra. Mueve el umbral: las casillas por debajo van al equipo de Rosa. Mira cuántas se cargan solas, cuántos errores pasan sin revisión y cuáles son las dudosas; las rojas son las que la red además se equivocaba.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/02-perdidas-y-salidas.html#02-lab-3

> **En la práctica.** **La reunión del umbral.** Paula llevó el laboratorio a una reunión con Simón y Rosa. Con el umbral en 0,90, la red carga sola el 87,4 % de las casillas de prueba y solo 3 de esas 437 están mal (0,7 %); el resto, 63 de 500, va a revisión, y entre ellas están 15 de los 18 errores de la red. Llevado a la oficina, son unas 45.000 casillas al mes para el equipo de Rosa en lugar de 360.000. Simón preguntó si se podía llegar a cero errores. Con el umbral en 0,999 no pasa ninguno, pero Rosa tendría que revisar las tres cuartas partes de todo. Rosa dio el criterio que faltaba: un número de documento mal cargado le cuesta a la oficina un trámite rechazado y una llamada, mucho más que revisar una casilla. Quedaron en elegir el umbral con ese costo, y en volver a medirlo cuando la red mejore. Antes, Paula tiene que entender cómo aprende la red: cómo la pérdida le dice a cada uno de los 13.258 pesos hacia dónde moverse.

## La idea clave

La última capa de la red y su pérdida dependen de la tarea: un número con error cuadrático medio, una probabilidad con entropía cruzada binaria, o una distribución con softmax y entropía cruzada. Softmax convierte puntajes en probabilidades; la entropía cruzada mira la probabilidad que la red le dio a la respuesta correcta y castiga sin límite a la red que se equivoca muy segura. La pérdida media es una función de todos los pesos, un paisaje donde entrenar significa bajar. Se optimiza la pérdida porque es suave; se reporta la métrica porque es la que le importa al negocio. La pérdida traduce «qué tan mal lo hizo» en un número que se puede minimizar.

## Pruébate

### Pruébate

- **¿Qué devuelve softmax para los puntajes 2, 1 y 0,1, y qué pasa si les sumas 5 a los tres?**
  Respuesta: Aproximadamente 0,659, 0,242 y 0,099, que suman 1. Sumar 5 a todos no cambia nada, porque softmax solo depende de las diferencias entre puntajes.
- **¿Por qué se resta el puntaje máximo antes de calcular softmax?**
  Respuesta: Para que ninguna exponencial se desborde: e elevado a 1.000 no cabe en la computadora. Restar una constante a todos los puntajes no cambia el resultado.
- **La red le da 0,5 a la clase correcta. ¿Cuánto vale la entropía cruzada? ¿Y si le diera 0,01?**
  Respuesta: −ln 0,5 = 0,693; con 0,01, −ln 0,01 = 4,605. La pérdida crece muy rápido cuando la red está segura de otra respuesta.
- **¿Por qué una red recién creada con diez clases tiene una pérdida cercana a 2,3?**
  Respuesta: Porque reparte la probabilidad casi por igual, unos 0,1 para cada clase, y −ln 0,1 = ln 10 ≈ 2,303.
- **¿Por qué no se entrena maximizando directamente la exactitud?**
  Respuesta: Porque la exactitud no cambia con movimientos pequeños de los pesos: es plana en casi todas partes y salta de golpe, así que no da una pendiente para saber hacia dónde mover los pesos. La entropía cruzada cambia suavemente.
- **Dos redes aciertan el 87 % y una tiene pérdida 0,49 y la otra 0,66. ¿Qué las diferencia?**
  Respuesta: La de pérdida mayor está demasiado segura: en los ejemplos que confunde le da una probabilidad muy baja a la respuesta correcta, y la entropía cruzada lo castiga fuerte, aunque la cantidad de aciertos sea la misma.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Por qué la entropía cruzada se llama así? ¿Qué mide la entropía de Shannon?
   Pista: busca «entropía de Shannon bits» y «cross-entropy information theory».
2. ¿Qué es la divergencia de Kullback-Leibler y qué relación tiene con la entropía cruzada?
   Pista: busca «KL divergence cross-entropy relationship».
3. ¿Qué es la pérdida de Huber y por qué se dice que combina lo mejor del error cuadrático y del absoluto?
   Pista: busca «Huber loss».
4. ¿Qué es el suavizado de etiquetas (*label smoothing*) y por qué puede mejorar una red que está demasiado segura?
   Pista: busca «label smoothing Szegedy 2016».
5. ¿Qué es la pérdida focal (*focal loss*) y para qué tipo de problema se inventó?
   Pista: busca «focal loss RetinaNet».

## Para saber más

### Para saber más

- [Deep Feedforward Networks](https://www.deeplearningbook.org/contents/mlp.html) · el capítulo 6 del libro de Goodfellow, Bengio y Courville; la sección 6.2 trata las salidas y las pérdidas, en inglés
- [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · la entropía cruzada en PyTorch: recibe los puntajes, no las probabilidades, y aplica softmax por dentro, en inglés
- [Visualizing the Loss Landscape of Neural Nets](https://arxiv.org/abs/1712.09913) · el artículo de 2018 que dibujó paisajes de pérdida de redes reales, en inglés
- [Linear classification](https://cs231n.github.io/linear-classify/) · las notas del curso CS231n de Stanford sobre puntajes, softmax y pérdidas, en inglés
