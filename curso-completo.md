# Aprendizaje profundo

> Cómo aprende una red neuronal, de la neurona a las redes convolucionales y recurrentes, con redes que se entrenan dentro de la página y el gradiente a la vista.

Autor: Alexander A. Ramírez M.. Licencia: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es). Sitio: https://aaramirez.github.io/aprendizaje-profundo/

---

# Tabla de contenido

*Los 10 capítulos con sus secciones y sus laboratorios.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/temario.html.

## Parte 1 · Las piezas

Qué es una red, cómo mide su error y cómo sabe hacia dónde corregir cada peso.

### 01. De la neurona a la red

El perceptrón, las capas y las funciones de activación: por qué apilar neuronas permite dibujar cualquier frontera.

- La neurona artificial: suma ponderada, sesgo y activación
- El perceptrón (1958) y el problema del XOR
- Capas ocultas: de una recta a fronteras curvas
- Funciones de activación: escalón, sigmoide, tanh, ReLU y sus parientes
- La red como una función con miles de perillas
- El aproximador universal: qué promete y qué no
- Los dígitos escritos a mano: el ejemplo que crece en todo el curso

**Laboratorios**

- Una red que se entrena en la página: agrega capas y neuronas y mira cómo cambia la frontera de decisión
- El XOR: una neurona sola no puede, dos capas sí
- Cambia la activación de ReLU a sigmoide y compara la forma de la frontera

**La idea clave:** Una red neuronal es una composición de funciones simples; la no linealidad entre capas es lo que le da su poder.

### 02. Medir el error: salidas y funciones de pérdida

Qué devuelve la red para regresión y para clasificación, softmax y entropía cruzada.

- La salida según la tarea: un número, una probabilidad o una distribución
- Softmax: de puntajes a probabilidades
- Error cuadrático medio para regresión
- Entropía cruzada para clasificación, y por qué castiga la confianza equivocada
- La pérdida como un paisaje sobre los pesos
- Pérdida frente a métrica: lo que se optimiza y lo que se reporta

**Laboratorios**

- Mueve los puntajes de tres clases y mira las probabilidades de softmax y la entropía cruzada
- El paisaje de pérdida de una red con dos pesos, en 3D

**La idea clave:** La pérdida traduce «qué tan mal lo hizo» en un número que se puede minimizar.

### 03. Retropropagación y grafos de cómputo

La regla de la cadena aplicada a una red: el error viaja hacia atrás y reparte la culpa entre los pesos.

- El grafo de cómputo: cada operación es un nodo
- La regla de la cadena, nodo por nodo
- El pase hacia adelante y el pase hacia atrás
- Diferenciación automática: lo que hacen PyTorch y JAX por ti
- Gradientes que se desvanecen y que explotan
- Historia: de Rumelhart, Hinton y Williams (1986) a las GPU

**Laboratorios**

- El gradiente que fluye hacia atrás: un grafo pequeño con los valores y las derivadas de cada nodo
- Apila capas sigmoides y mira cómo el gradiente se hace casi cero en las primeras

**La idea clave:** Retropropagación: calcular todos los gradientes con un solo recorrido hacia atrás.

## Parte 2 · Entrenar bien

Saber el gradiente no basta: hay que bajar por el paisaje sin perderse y sin memorizar los datos.

### 04. Optimización: SGD, momento, Adam y la tasa de aprendizaje

Cómo se baja por el paisaje de pérdida y por qué la tasa de aprendizaje es la perilla más importante.

- Descenso por gradiente: un paso en la dirección que más baja
- Por lotes, estocástico y por minilotes
- La tasa de aprendizaje: muy chica, muy grande y justa
- Momento y Nesterov: la bola que rueda
- AdaGrad, RMSProp y Adam: una tasa por peso
- Calendarios de la tasa: calentamiento, decaimiento y coseno
- Inicializar los pesos: Xavier y He

**Laboratorios**

- Optimizadores compitiendo sobre una superficie: SGD, momento y Adam salen del mismo punto
- Mueve la tasa de aprendizaje y mira la curva de pérdida: lenta, justa, oscilante y divergente

**La idea clave:** La tasa de aprendizaje es el primer hiperparámetro que se ajusta, y Adam es el punto de partida razonable.

### 05. Regularización: dropout, normalización, aumento de datos y parada temprana

Las técnicas que evitan que una red con millones de pesos memorice el conjunto de entrenamiento.

- Sobreajuste en redes grandes: la curva de validación que sube
- Penalizar los pesos: decaimiento de pesos (L2)
- *Dropout*: apagar neuronas al azar
- Normalización por lotes y por capa
- Aumento de datos: rotar, recortar y cambiar el color
- Parada temprana
- Sesgo y varianza en redes: el resumen está en Aprendizaje automático

**Laboratorios**

- Entrena con y sin *dropout* y compara las curvas de entrenamiento y validación
- Aumento de datos: elige transformaciones y mira los dígitos nuevos que genera
- Parada temprana: detén el entrenamiento en el mejor punto de validación

**La idea clave:** Regularizar es ponerle límites a la red para que aprenda el patrón y no los ejemplos.

## Parte 3 · Arquitecturas

La forma de la red se adapta a la forma de los datos: cuadrículas para imágenes, secuencias para texto y tiempo.

### 06. Redes convolucionales y visión

Filtros que recorren la imagen, mapas de características y las arquitecturas que ganaron ImageNet.

- Por qué una red densa no sirve para imágenes
- La convolución: un filtro que recorre la imagen
- Paso, relleno y canales
- *Pooling* y la jerarquía de características: bordes, formas, objetos
- LeNet, AlexNet (2012), VGG y ResNet con sus conexiones residuales
- Más allá de clasificar: detección y segmentación
- Qué mira la red: mapas de activación y de saliencia

**Laboratorios**

- Dibuja un filtro de 3×3 y aplícalo a una imagen: bordes, desenfoque, relieve
- Filtros que se ven aprender: los de la primera capa durante el entrenamiento con dígitos
- Dibuja un dígito y mira las activaciones de cada capa hasta la predicción

**La idea clave:** Compartir pesos en el espacio: el mismo filtro detecta el mismo patrón en cualquier lugar de la imagen.

### 07. Redes recurrentes y secuencias

Redes con memoria para texto, audio y series de tiempo, y por qué se quedaron cortas.

- Datos en secuencia: el orden importa
- La red recurrente: el mismo bloque aplicado en cada paso
- Retropropagación en el tiempo
- La memoria que se desvanece
- LSTM y GRU: compuertas que deciden qué recordar
- Secuencia a secuencia y el cuello de botella del vector fijo
- El puente hacia la atención: el Transformer está en Modelos de IA

**Laboratorios**

- La memoria que se desvanece: cuánto recuerda una red recurrente simple y una LSTM de lo que vio hace 5, 20 y 50 pasos
- Las compuertas de una LSTM, abiertas y cerradas, mientras lee una frase

**La idea clave:** Compartir pesos en el tiempo, y las compuertas como solución al gradiente que se desvanece.

### 08. Aprender representaciones: autoencoders, VAE y GAN

Redes que comprimen, reconstruyen e inventan datos nuevos.

- El autoencoder: comprimir y reconstruir
- El espacio latente: dígitos parecidos quedan cerca
- Autoencoders para detectar anomalías
- VAE: un espacio latente del que se puede muestrear
- GAN: un generador y un discriminador que compiten
- Los modelos de difusión y los embeddings de texto están en Modelos de IA

**Laboratorios**

- Recorre el espacio latente de dos dimensiones y mira cómo un 3 se convierte en un 8
- Un autoencoder que marca como anómalos los dígitos que no se parecen a los que vio
- Una GAN en cámara lenta: las muestras del generador época por época

**La idea clave:** Una red puede aprender una representación compacta de los datos, y esa representación sirve para buscar, detectar y generar.

## Parte 4 · En la práctica

Casi nadie entrena desde cero: se parte de un modelo preentrenado y se trabaja con una librería y una GPU.

### 09. Transferencia de aprendizaje y ajuste de modelos preentrenados

Reusar lo que una red aprendió con millones de imágenes para un problema con pocos datos.

- Por qué las primeras capas sirven para casi todo
- Extraer características: congelar la red y entrenar solo la cabeza
- Ajuste fino: descongelar capas con una tasa de aprendizaje baja
- Cuántos datos hacen falta
- Dónde encontrar modelos: los repositorios de modelos y sus licencias
- El ajuste fino de modelos de lenguaje está en Modelos de IA

**Laboratorios**

- Con 50 imágenes: entrenar desde cero frente a ajustar un modelo preentrenado, con la precisión de cada uno
- Elige cuántas capas descongelar y mira el resultado y el tiempo de entrenamiento

**La idea clave:** Partir de un modelo preentrenado es la opción por defecto; entrenar desde cero es la excepción.

### 10. PyTorch en la práctica: tensores, entrenamiento y GPU

El ciclo de entrenamiento completo en código, de los tensores al modelo guardado.

- Tensores: forma, tipo y dispositivo
- `autograd`: la retropropagación del capítulo 3, en una línea
- `nn.Module`, `Dataset` y `DataLoader`
- El ciclo de entrenamiento: pase hacia adelante, pérdida, `backward`, `step`
- GPU: cuándo ayuda, memoria y precisión mixta
- Depurar una red que no aprende: una lista de revisión
- Guardar y cargar el modelo; servirlo en producción está en IA en producción (MLOps)

**Laboratorios**

- Formas de tensores: arma una operación y mira la forma que resulta, o el error que da
- El ciclo de entrenamiento paso a paso, con cada línea de código resaltada mientras corre
- Proyecto: la red de dígitos del curso, completa en PyTorch, con su curva de pérdida

**La idea clave:** El ciclo de entrenamiento de cinco líneas es el mismo para una red pequeña y para un modelo enorme.

---

# De la neurona a la red

*Una neurona artificial suma, pesa y decide; sola, solo sabe trazar rectas. Este capítulo la conecta en capas, muestra por qué la no linealidad entre capas lo cambia todo y presenta el problema que acompaña al curso: leer dígitos escritos a mano.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html.

## La neurona artificial: suma ponderada, sesgo y activación

Paula Medina acaba de llegar a la oficina de digitalización de Trámites Ejemplo, un servicio de trámites ficticio que recibe unos 12.000 formularios en papel al mes. Cada formulario tiene unas 30 casillas con dígitos escritos a mano: el número de documento, un teléfono, un código postal, una fecha. Ocho personas los teclean uno por uno. Simón Arce, el jefe de la oficina, le hizo un pedido corto: «que la computadora lea las casillas y que mi gente revise solo las dudosas».

Paula viene de construir modelos con scikit-learn y sabe que un clasificador aprende de ejemplos. Lo nuevo es la herramienta: una **red neuronal** (*neural network*), un modelo hecho de muchas piezas pequeñas e iguales conectadas entre sí. Para entender la red hay que entender primero la pieza.

> **Imagínalo así.** Piensa en un comité que decide si aprobar un gasto. Cada miembro opina, pero no todos pesan igual: el gerente de finanzas cuenta el triple, un opositor resta. El comité suma las opiniones con sus pesos, compara la suma con lo exigente que es (un comité estricto pide más votos) y decide. Una neurona artificial hace exactamente eso con números.

Una **neurona artificial** (*artificial neuron*) recibe varias entradas $x_1, x_2, \dots, x_n$, por ejemplo la intensidad de tinta de algunos píxeles. Multiplica cada una por un **peso** (*weight*) $w_i$, que dice cuánto importa esa entrada y en qué sentido: un peso positivo empuja la respuesta hacia arriba y uno negativo la empuja hacia abajo. Suma todo y le agrega un **sesgo** (*bias*) $b$, un número que corre el punto de decisión, como la exigencia del comité. El resultado es la **suma ponderada** (*weighted sum*):

$$
z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b
$$

Por último aplica una **función de activación** (*activation function*) $f$, que convierte la suma en la salida de la neurona: $a = f(z)$. Puede ser un «sí o no», un número entre 0 y 1, o simplemente «la suma si es positiva y cero si no». Ese número $a$ se llama la **activación** (*activation*) de la neurona.

*Diagrama: **Una neurona artificial, con números.** Se lee de izquierda a derecha. Entran tres píxeles (0,8, 0,2 y 1,0). Cada flecha lleva un peso: azul si es positivo, rojo si es negativo, más gruesa cuanto más pesa. El círculo suma los productos y el sesgo: 0,8·1,5 + 0,2·(−2) + 1,0·0,5 − 0,4 = 0,9. La caja de activación aplica ReLU, que deja pasar los valores positivos, y sale 0,9; con una sigmoide habría salido 0,71.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-diagrama-1))

El nombre viene de la biología, y la comparación sirve hasta cierto punto. Una neurona del cerebro recibe señales por sus dendritas, las integra y, si superan un umbral, dispara por su axón. En 1943, Warren McCulloch y Walter Pitts propusieron un modelo matemático de esa idea: entradas que se suman y una salida que se enciende al pasar un umbral. La neurona artificial moderna desciende de ese modelo, pero es una caricatura útil, no una copia: las neuronas reales son mucho más complejas, y para entender las redes de este curso no hace falta saber nada de biología.

Lo que sí importa es qué puede decidir una neurona sola. Paula la prueba con el par de dígitos que más le cuesta al equipo de Rosa Duarte, la coordinadora de los transcriptores: el 4 abierto que parece un 9. Cada imagen tiene 196 píxeles, así que la neurona tiene 196 pesos y un sesgo, y una activación que da un número entre 0 y 1: cerca de 1 si cree que es un 9, cerca de 0 si cree que es un 4. Entrenada con los 11.791 cuatros y nueves de MNIST, acierta el 95,9 % de los 1.991 de prueba. Nada mal para una sola pieza. Pero esa pieza tiene un límite, y es geométrico.

## El perceptrón (1958) y el problema del XOR

En 1958, el psicólogo Frank Rosenblatt presentó el **perceptrón** (*perceptron*): una neurona con activación de escalón (responde 1 si la suma pasa de cero y 0 si no) y, sobre todo, una regla para que aprendiera sola. La **regla del perceptrón** es sencilla: se le muestra un ejemplo; si acierta, no se toca nada; si se equivoca, cada peso se corre un poco en la dirección que habría dado la respuesta correcta. Rosenblatt construyó además una máquina, el Mark I Perceptron, con una cámara de 20 × 20 fotoceldas que aprendía a distinguir figuras simples. La prensa de la época anunció máquinas que pronto caminarían, hablarían y serían conscientes de sí mismas.

Una neurona con escalón divide las entradas en dos grupos con una frontera. Con dos entradas, esa frontera es una **recta** en el plano: de un lado responde 1 y del otro 0. Con 196 entradas, es su equivalente en 196 dimensiones, un **hiperplano** (*hyperplane*). Por eso se dice que la neurona es un **clasificador lineal** (*linear classifier*): solo separa bien los grupos que se pueden separar con un corte recto.

El problema más famoso que no cumple esa condición es el **XOR** (*exclusive or*, «o exclusivo»): con dos entradas que valen 0 o 1, la respuesta es 1 si las entradas son distintas y 0 si son iguales. Los casos (0,1) y (1,0) dan 1; los casos (0,0) y (1,1) dan 0. Están en las esquinas opuestas de un cuadrado, cruzados, y ninguna recta deja los dos de un lado y los otros dos del otro.

> **Laboratorio interactivo: El XOR: una neurona sola no puede, dos capas sí**
>
> En el primer modo, mueve los dos pesos y el sesgo de una neurona y trata de acertar los cuatro casos: vas a llegar a tres. En el segundo, mira cómo la regla del perceptrón corrige un caso y descompone otro, sin terminar nunca. En el tercero, entrena una red con dos neuronas ocultas y mira el panel de la derecha: lo que ven las neuronas ocultas.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-lab-2

En 1969, Marvin Minsky y Seymour Papert publicaron *Perceptrons*, un libro que demostró con rigor estos límites. Sabían que agregar una capa intermedia de neuronas resolvía el XOR; lo que nadie sabía era cómo entrenar esa capa, porque la regla del perceptrón solo dice cómo corregir la neurona que da la respuesta final. El libro coincidió con el fin del entusiasmo y del dinero para estas investigaciones, y el campo entró en el primer **invierno de la IA** (*AI winter*). La salida llegó en los años ochenta con un método para entrenar todas las capas a la vez, la retropropagación del capítulo 3.

*Diagrama: **El XOR y cómo lo resuelven dos capas.** Arriba, tres tablas lógicas dibujadas en el plano (círculo azul = 0, triángulo rojo = 1). El «Y» y el «O» se separan con una recta; el XOR no, porque sus casos están cruzados. Abajo, una red con pesos puestos a mano: la neurona oculta h₁ calcula el «O» (basta una entrada en 1), h₂ calcula el «Y» (las dos en 1) y la salida responde 1 cuando h₁ está encendida y h₂ apagada. Dos rectas y una combinación hacen lo que una recta sola no puede.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-diagrama-2))

## Capas ocultas: de una recta a fronteras curvas

La solución del XOR muestra el truco de todas las redes: poner neuronas entre la entrada y la salida. Esas neuronas forman una **capa oculta** (*hidden layer*), oculta porque nadie le dice qué tiene que calcular: el entrenamiento lo decide. Cada neurona oculta traza su propia frontera sobre las entradas, y la neurona de salida combina esas fronteras. Si se agregan más capas ocultas, cada una trabaja sobre lo que calculó la anterior.

> **Imagínalo así.** Con una regla y un lápiz solo puedes trazar rectas. Pero con varias rectas puedes recortar un triángulo, un hexágono, un polígono de cien lados que ya parece un círculo. Una capa oculta le da a la red varias reglas; la capa de salida decide qué recortes se suman y cuáles se restan.

Una red así, con capas donde cada neurona recibe las salidas de **todas** las neuronas de la capa anterior, se llama **red densa** o **totalmente conectada** (*fully connected network*), y también **perceptrón multicapa** (*multilayer perceptron*, MLP), aunque sus neuronas ya no usen el escalón del perceptrón original. La información va siempre hacia adelante, de la entrada a la salida, sin volver atrás: por eso es una **red prealimentada** (*feedforward network*). El número de capas es la **profundidad** (*depth*) de la red y el número de neuronas de una capa es su **ancho** (*width*). De la profundidad viene el nombre del campo: **aprendizaje profundo** (*deep learning*) es aprender con redes de muchas capas.

> **Laboratorio interactivo: Una red que se entrena en la página: agrega capas y neuronas y mira cómo cambia la frontera de decisión**
>
> Elige unos datos, el número de capas ocultas y de neuronas, y pulsa «Entrenar». La zona azul es donde la red responde «clase 0» y la roja, «clase 1»; la línea negra es la frontera. Empieza con el círculo y una capa de dos neuronas, sube a tres o cuatro, y después prueba la espiral con una sola capa y con tres.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-lab-1

En el laboratorio se ve la geometría. Con cero capas ocultas, la red es una sola neurona y la frontera es una recta, haga lo que haga el entrenamiento. Con una capa de dos neuronas, el círculo queda mal recortado; con tres o cuatro, la frontera ya lo rodea. La espiral necesita más: varias capas, porque cada capa dobla y recorta lo que le entrega la anterior. Fíjate también en la curva de pérdida: baja rápido al principio y después se aplana. Ese número es el error de la red, y el capítulo 2 explica cómo se calcula.

## Funciones de activación: escalón, sigmoide, tanh, ReLU y sus parientes

La activación parece un detalle y es la pieza clave. Supón que se quita: cada neurona entrega su suma ponderada tal cual. Una capa calcula entonces una función lineal de las entradas, la siguiente calcula una función lineal de esa función lineal, y el resultado vuelve a ser lineal. Diez capas sin activación equivalen a una sola, y la frontera vuelve a ser una recta. La **no linealidad** (*nonlinearity*) entre capas es lo que impide que las capas se aplasten en una.

> **Imagínalo así.** Doblar un papel es una operación lineal: si lo doblas diez veces sobre la misma línea, sigue siendo una línea. Las activaciones son los pliegues en ángulos distintos: cada uno cambia la forma de lo que viene después, y con suficientes pliegues haces una grulla de papel.

Estas son las activaciones que vas a encontrar:

| Activación | Fórmula | Salida | Dónde se usa |
|---|---|---|---|
| **Escalón** (*step*) | 1 si $z > 0$, si no 0 | 0 o 1 | El perceptrón original. No sirve para entrenar con gradientes: su pendiente es cero |
| **Sigmoide** (*sigmoid*) | $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ | de 0 a 1 | La salida de una clasificación sí/no (capítulo 2). En capas ocultas, casi abandonada |
| **Tangente hiperbólica** (*tanh*) | $\tanh(z)$ | de −1 a 1 | Centrada en cero; clásica en redes recurrentes (capítulo 7) |
| **ReLU** (*Rectified Linear Unit*, unidad lineal rectificada) | $\max(0, z)$ | de 0 a ∞ | La opción por defecto en capas ocultas desde 2012 |
| **ReLU con fuga** (*leaky ReLU*) | $z$ si $z>0$, si no $0{,}01\,z$ | de −∞ a ∞ | Como ReLU, pero con una pequeña pendiente para los negativos |
| **GELU** (*Gaussian Error Linear Unit*) | $z\,\Phi(z)$ | desde ≈ −0,17 | Una ReLU suave; la usan los Transformers |

La sigmoide fue la favorita durante décadas porque es suave y su salida se lee como una probabilidad. Tiene un defecto que el capítulo 3 explica a fondo: su pendiente nunca pasa de 0,25 y se hace casi cero lejos del centro, y en redes profundas eso frena el aprendizaje de las primeras capas. La ReLU es casi tonta (deja pasar lo positivo y anula lo negativo), pero es rapidísima de calcular, su pendiente vale 1 en toda la zona positiva y, en la práctica, entrena redes profundas mucho mejor. Se popularizó entre 2010 y 2012, y la red AlexNet, que ganó el concurso ImageNet en 2012, la usaba.

*Diagrama: **Seis funciones de activación.** Cada panel dibuja la función entre z = −4 y z = 4, con los ejes en gris. Debajo, el rango de la salida, cómo es su pendiente y dónde se usa. El escalón es plano en todas partes salvo en el salto; la sigmoide y tanh son eses suaves que se aplanan en los extremos; ReLU, ReLU con fuga y GELU son casi una recta en la zona positiva. Esa diferencia de pendientes decide qué tan bien aprende una red profunda.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-diagrama-3))

> **Laboratorio interactivo: Cambia la activación de ReLU a sigmoide y compara la forma de la frontera**
>
> Las dos redes tienen la misma forma (2 → 8 → 8 → 1), los mismos pesos iniciales y el mismo optimizador; solo cambia la activación de las capas ocultas. Entrena las dos y compara. Después elige «Lineal» en el panel derecho y mira qué pasa con el círculo; termina con «Escalón».
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-lab-3

Con ReLU, la frontera es un polígono: cada neurona aporta un pliegue recto y la red los pega. Con sigmoide o tanh, la frontera es curva y suave. Con la activación lineal no hay forma de rodear el círculo, por más neuronas que tenga la red. Y con el escalón la red casi no aprende, aunque tenga la misma forma: como su pendiente es cero, el método de entrenamiento del capítulo 3 no recibe ninguna pista sobre hacia dónde corregir las capas ocultas. Esa es la razón por la que se abandonó el escalón de Rosenblatt.

## La red como una función con miles de perillas

Visto de lejos, una red es una función: recibe 196 números (una imagen) y devuelve 10 (un puntaje por dígito). Lo que la define son sus pesos y sesgos, que en conjunto se llaman **parámetros** (*parameters*). Cada parámetro es una perilla: girarla cambia un poco lo que la red responde. **Entrenar** (*training*) es buscar la posición de todas las perillas que hace que la red acierte con los ejemplos.

> **Imagínalo así.** Imagina una consola de sonido con 13.258 perillas y una canción que suena mal. Nadie podría ajustarlas a oído una por una. Lo que hace el entrenamiento es medir qué tan mal suena (capítulo 2), averiguar hacia dónde conviene girar cada perilla para que suene un poco mejor (capítulo 3), girarlas todas a la vez un poquito (capítulo 4) y repetir miles de veces.

La red de referencia del curso tiene la forma 196 → 64 → 10. La capa oculta tiene 64 neuronas y cada una recibe los 196 píxeles, así que tiene 196 × 64 = 12.544 pesos más 64 sesgos. La salida tiene 10 neuronas que reciben las 64 activaciones ocultas: 64 × 10 = 640 pesos más 10 sesgos. En total, **13.258 parámetros**. No es mucho: los modelos de lenguaje actuales tienen miles de millones.

Distinto de los parámetros son los **hiperparámetros** (*hyperparameters*): las decisiones que se toman antes de entrenar y que el entrenamiento no cambia, como el número de capas, el ancho, la activación o la tasa de aprendizaje. Los parámetros los aprende la red; los hiperparámetros los elige Paula.

Hay una forma compacta de escribir lo que hace una capa entera. Si los 196 píxeles forman el vector $\mathbf{x}$, los pesos de la capa forman una matriz $W$ de 64 filas (una por neurona) y 196 columnas, y los sesgos forman el vector $\mathbf{b}$, entonces las 64 sumas ponderadas son el producto $W\mathbf{x} + \mathbf{b}$, y las activaciones son $\mathbf{a} = f(W\mathbf{x} + \mathbf{b})$, aplicando $f$ a cada número. La red completa es una composición de funciones: $\text{salida} = g(W_2\, f(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2)$. Calcular la salida a partir de la entrada, capa por capa, se llama **pase hacia adelante** (*forward pass*). Por eso las redes son, por dentro, multiplicaciones de matrices, y por eso corren tan rápido en las **GPU** (*Graphics Processing Unit*, unidad de procesamiento gráfico), chips hechos para multiplicar matrices. El repaso de vectores y matrices está en [Mate para ML](https://aaramirez.github.io/mate/) y la teoría completa, en [Álgebra lineal](https://aaramirez.github.io/mate-algebra-lineal/temario.html).

*Diagrama: **La red densa de referencia del curso, con un dígito real.** A la izquierda, un 4 de la muestra en 14 × 14 píxeles. Se aplana en una fila de 196 entradas (naranja), que llegan a las 64 neuronas ocultas (azul); el verde dentro de cada una es su activación con este dígito. Las 10 neuronas de salida (rosa), una por dígito, terminan en una softmax que reparte la probabilidad: el 4 se lleva el 99,6 %. Abajo, la cuenta de los 13.258 parámetros.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-diagrama-4))

## El aproximador universal: qué promete y qué no

Si una capa oculta permite recortar polígonos, ¿hasta dónde llega? En 1989, George Cybenko demostró que una red con **una sola capa oculta** y activación sigmoide puede aproximar **cualquier** función continua (sobre una región acotada) con el error tan pequeño como se quiera, siempre que tenga suficientes neuronas. Kurt Hornik y sus colegas probaron ese mismo año y en 1991 que el resultado no depende de la sigmoide: vale para casi cualquier activación no lineal. Es el **teorema del aproximador universal** (*universal approximation theorem*).

> **Imagínalo así.** Con suficientes ladrillos de Lego puedes aproximar la forma de cualquier escultura. El teorema garantiza que los ladrillos alcanzan. No dice cuántos vas a necesitar, ni cómo encontrar dónde va cada uno, ni si la escultura se parecerá al modelo vista desde un ángulo que no miraste.

El teorema es una promesa de existencia, y conviene leer la letra chica:

- **No dice cuántas neuronas.** Para algunas funciones, una sola capa necesita una cantidad astronómica. Con varias capas, la misma función se logra a menudo con muchísimas menos: la profundidad reutiliza lo que calcularon las capas anteriores. Por eso las redes útiles son profundas y no solo anchas.
- **No dice cómo encontrar los pesos.** Que existan no significa que el entrenamiento los halle: puede quedarse atascado, como la red de dos neuronas ocultas que a veces no resuelve el XOR en el laboratorio.
- **No dice nada de generalizar.** Una red puede ajustar a la perfección los ejemplos de entrenamiento y fallar con los nuevos. Eso es el **sobreajuste** (*overfitting*) que viste en [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html), y con millones de perillas el riesgo es mayor; el capítulo 5 se dedica a evitarlo.

En resumen: el teorema explica por qué las redes son tan flexibles, pero el trabajo real está en entrenarlas bien y en que lo aprendido sirva para datos que no vieron.

## Los dígitos escritos a mano: el ejemplo que crece en todo el curso

Para que cada idea tenga un caso concreto, el curso resuelve un solo problema de punta a punta: reconocer **dígitos escritos a mano**. Es el problema de Paula en la oficina de digitalización, y también uno de los más importantes en la historia de las redes.

Las personas que aparecen:

- **Paula Medina**, científica de datos: viene del aprendizaje automático clásico y aquí aprende redes.
- **Simón Arce**, jefe de la oficina de digitalización: dueño del problema; mide en formularios por día y en errores que llegan a la base de datos.
- **Rosa Duarte**, coordinadora de los ocho transcriptores: revisa las casillas dudosas y conoce los casos difíciles, el 4 que parece 9, el 1 con base que parece 7, el 3 y el 8 apretados.
- **Bruno Salgado**, ingeniero de sistemas: mantiene el escáner, que ya recorta cada casilla y la normaliza, y pregunta dónde va a correr el modelo.

Los formularios de la oficina tienen datos personales y todavía no hay casillas etiquetadas, así que Paula trabaja con un sustituto público: **MNIST** (*Modified National Institute of Standards and Technology database*). Lo armaron Yann LeCun, Corinna Cortes y Christopher Burges en 1998 a partir de dos bases del NIST, el instituto de normas de Estados Unidos: una con dígitos escritos por empleados de la Oficina del Censo y otra por estudiantes de secundaria. Tiene 60.000 imágenes de **entrenamiento** y 10.000 de **prueba**, escritas por personas distintas. Cada dígito se escaló para caber en una caja de 20 × 20 píxeles sin deformarse y se centró, por su centro de masa, en una imagen de 28 × 28 en tonos de gris: el mismo preprocesamiento que Bruno aplica a las casillas escaneadas. Es público y se redistribuye libremente; el catálogo de [Hugging Face](https://huggingface.co/datasets/ylecun/mnist) lo publica con licencia MIT.

> **Un caso real.** El problema no es de juguete. A fines de los años ochenta, el servicio postal de Estados Unidos necesitaba leer los códigos postales escritos a mano en millones de sobres, y los laboratorios Bell de AT&T entrenaron redes para hacerlo. De ese trabajo salió LeNet, la red convolucional de Yann LeCun y su equipo, que a fines de los noventa leía una parte importante de los cheques que se procesaban en los bancos de Estados Unidos. MNIST nació en ese contexto, como una prueba común para comparar métodos, y el capítulo 6 vuelve sobre LeNet.

Los laboratorios del curso usan una **muestra de 2.000 dígitos de MNIST**: 1.500 para entrenar y 500 para medir, 150 y 50 de cada dígito. Para que las redes entrenen en segundos dentro de la página, también en un celular, cada imagen se reduce a **14 × 14 píxeles** (cada bloque de 2 × 2 se promedia) con 16 tonos de gris. Las prácticas, en tu computadora, usan las imágenes completas de 28 × 28.

Con esos datos, el curso recorre una escalera. Estas son las cifras de referencia, medidas con la semilla 42 en los 10.000 dígitos de prueba:

| Modelo | Qué decide | Parámetros | Exactitud en prueba |
|---|---|---|---|
| Una neurona | ¿4 o 9? | 197 | 95,9 % |
| Una capa softmax (10 neuronas, sin capa oculta) | los diez dígitos | 1.970 | 91,4 % |
| Red densa de referencia 196 → 64 → 10 | los diez dígitos | 13.258 | 97,1 % |
| Red convolucional (capítulo 6) | los diez dígitos | menos que la densa | alrededor de 99 % |

La **exactitud** (*accuracy*) es la proporción de aciertos. Que la capa softmax acierte menos que la neurona no es un retroceso: la neurona elige entre dos dígitos, la capa entre diez. Y entrenada solo con los 1.500 dígitos de la muestra, como en los laboratorios de los capítulos siguientes, la misma red densa llega al 89,4 %: con menos datos se aprende menos, una lección que vuelve en los capítulos 5 y 9.

*Diagrama: **La ruta del curso.** Arriba, el mismo problema resuelto con modelos cada vez mejores, con la exactitud de cada uno en los dígitos de prueba de MNIST: una neurona (dos dígitos), una capa softmax, la red densa de referencia, la convolucional y, al final, un modelo preentrenado ajustado con pocos datos propios. En el medio, las piezas que sostienen todo, una por capítulo: la pérdida, la retropropagación, la optimización y la regularización. Abajo, las otras dos familias de arquitecturas: las redes para secuencias y las que aprenden representaciones.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-diagrama-5))

> **Laboratorio interactivo: Dibuja un dígito y mira qué responde la red de referencia**
>
> Dibuja un número grande en el recuadro, con el ratón o con el dedo. La red densa de referencia, entrenada con los 60.000 dígitos de MNIST, lo reduce a 14 × 14 como lo ve ella y reparte la probabilidad entre los diez dígitos. Prueba un 4 abierto, un 7 con raya, un 1 con base. También puedes pedir dígitos de MNIST.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html#01-lab-4

Los dos laboratorios con dígitos muestran el resultado final. Las prácticas te llevan al principio: bajar los datos y abrir una imagen.

### Práctica (en la terminal): Crea la carpeta del curso y descarga MNIST

Vas a crear la carpeta `digitos`, un entorno virtual con numpy y los datos de MNIST en un solo archivo. Necesitas Python 3.10 o más reciente y unos 60 MB de espacio.

```
# Windows
mkdir $HOME\digitos
cd $HOME\digitos
python -m venv .venv
.venv\Scripts\activate
pip install numpy

# macOS y Linux
mkdir -p ~/digitos
cd ~/digitos
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
```

1. Guarda este programa como `descargar_mnist.py` dentro de `digitos`:

```
"""Descarga MNIST y lo guarda como un solo archivo de numpy: datos/mnist.npz.

MNIST: 70.000 dígitos escritos a mano, de 28 x 28 píxeles en gris (0 = fondo, 255 = tinta).
Los archivos originales usan el formato IDX: una cabecera con el número de imágenes y su
tamaño, y después los píxeles uno tras otro, un byte cada uno.

Uso: python descargar_mnist.py
"""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

ESPEJO = "https://ossci-datasets.s3.amazonaws.com/mnist/"   # el espejo que usa torchvision
ARCHIVOS = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}
CARPETA = Path("datos")

def leer_idx(datos):
    """Lee un archivo IDX: 2 bytes en cero, el tipo, cuántas dimensiones y su tamaño."""
    dims = datos[3]
    forma = [int.from_bytes(datos[4 + 4 * i: 8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(datos, dtype=np.uint8, offset=4 + 4 * dims).reshape(forma)

CARPETA.mkdir(exist_ok=True)
arreglos = {}
for clave, nombre in ARCHIVOS.items():
    destino = CARPETA / nombre
    if not destino.exists():
        print("Descargando", nombre)
        urllib.request.urlretrieve(ESPEJO + nombre, destino)
    arreglos[clave] = leer_idx(gzip.decompress(destino.read_bytes()))

np.savez_compressed(CARPETA / "mnist.npz", **arreglos)
for clave, a in arreglos.items():
    print(f"{clave:8} forma {a.shape}  tipo {a.dtype}")
print("Primeras 10 etiquetas de entrenamiento:", arreglos["y_train"][:10])
print("Guardado en", CARPETA / "mnist.npz")
```

2. Córrelo:

```
# Windows
python descargar_mnist.py

# macOS y Linux
python3 descargar_mnist.py
```

3. Mira la carpeta `datos`: deberías ver los cuatro archivos `.gz` y `mnist.npz`.

**Qué observar:** el programa baja unos 11 MB en pocos segundos y muestra la **forma** (*shape*) de cada arreglo: `(60000, 28, 28)` para las imágenes de entrenamiento y `(10000, 28, 28)` para las de prueba, de tipo `uint8` (enteros de 0 a 255, un byte por píxel). Las etiquetas son un número por imagen; las diez primeras son `5 0 4 1 9 2 1 3 1 4`. Si lo corres otra vez, no descarga nada: usa los `.gz` que ya tiene. Toda la base cabe en 11 MB comprimida: es pequeña para los estándares de hoy, y por eso se entrena en minutos en un portátil.

### Práctica (en la terminal): Un dígito por dentro y una red que todavía no aprendió nada

Vas a ver una imagen como la ve la computadora, una tabla de números, y a pasar los 10.000 dígitos de prueba por una red 784 → 64 → 10 con pesos al azar. Con el entorno activado y dentro de `digitos`:

1. Guarda este programa como `ver_digito.py`:

```
"""Un dígito de MNIST por dentro, y lo que responde una red que todavía no aprendió nada."""
import numpy as np

d = np.load("datos/mnist.npz")
x, y = d["x_train"], d["y_train"]
print("Imágenes de entrenamiento:", len(x), "· de prueba:", len(d["x_test"]))
print("Cuántas hay de cada dígito (del 0 al 9):", np.bincount(y))

i = 0
print(f"\nLa imagen {i} es un {y[i]}. Sus 28 x 28 píxeles, de 0 (fondo) a 255 (tinta):")
tonos = " .:-=+*#%@"
for fila in x[i]:
    print("".join(tonos[int(v) * len(tonos) // 256] * 2 for v in fila))
print("Fila 7, columnas 6 a 13:", x[i][7, 6:14])

# Una red 784-64-10 con pesos al azar: todavía no aprendió nada
rng = np.random.default_rng(42)
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 64)); b1 = np.zeros(64)
W2 = rng.normal(0, np.sqrt(2 / 64), (64, 10));   b2 = np.zeros(10)
X = d["x_test"].reshape(-1, 784) / 255           # 10.000 imágenes, cada una como 784 números de 0 a 1
h = np.maximum(X @ W1 + b1, 0)                   # capa oculta: suma ponderada y ReLU
z = h @ W2 + b2                                  # 10 puntajes por imagen
pred = z.argmax(axis=1)                          # el dígito con el puntaje más alto
print("\nPesos y sesgos de la red:", W1.size + b1.size + W2.size + b2.size)
print("Puntajes de la primera imagen de prueba (un", d["y_test"][0], "):", np.round(z[0], 2))
print(f"Aciertos sin entrenar: {(pred == d['y_test']).mean():.1%}")
print("Cuántas veces elige cada dígito:", np.bincount(pred, minlength=10))
```

2. Córrelo:

```
# Windows
python ver_digito.py

# macOS y Linux
python3 ver_digito.py
```

3. Busca el dígito dibujado con caracteres y compara la fila de números con el dibujo.

**Qué observar:** la primera imagen es un 5, y en la terminal aparece dibujado con caracteres más oscuros donde hay más tinta. La fila 7 muestra el borde del trazo: `0 49 238 253 253…`, de fondo a tinta plena en dos píxeles. Las clases están casi balanceadas (de 5.421 cincos a 6.742 unos). La red tiene 50.890 parámetros (784 × 64 + 64 + 64 × 10 + 10) y el pase hacia adelante son dos multiplicaciones de matrices, `X @ W1` y `h @ W2`, para las 10.000 imágenes a la vez. Sin entrenar, acierta el 8,8 %, menos que el 10 % de adivinar al azar, y elige casi siempre el 2, el 5 o el 9: sus pesos al azar favorecen unas salidas sobre otras. Todo lo que sigue en el curso es cómo pasar de ese 8,8 % a más del 96 %. Con otra versión de numpy, las cifras de la red pueden cambiar un poco.

> **En la práctica.** **La primera reunión.** Paula le mostró a Simón la red de referencia clasificando dígitos dibujados en su pantalla. Simón preguntó lo que pregunta siempre: «¿cuántos errores llegan a la base?». Paula le explicó que la red no responde solo un dígito, sino una probabilidad para cada uno, y que esa confianza permite mandar a Rosa solo las casillas dudosas. Bruno pidió que el modelo fuera chico, para correr en el servidor del escáner sin comprar equipos: los 13.258 parámetros de la red densa ocupan menos que una foto. Acordaron tres cosas: medir siempre con dígitos que la red no vio, empezar con MNIST mientras el equipo de Rosa etiqueta casillas propias, y decidir el umbral de confianza con números. Ese umbral necesita entender qué devuelve exactamente la red y cómo se mide su error: es el tema del capítulo 2.

## La idea clave

Una neurona artificial calcula una suma ponderada de sus entradas, le agrega un sesgo y aplica una función de activación. Sola, solo traza una frontera recta: por eso no puede con el XOR. Al apilar neuronas en capas, cada capa oculta recorta y dobla lo que recibe de la anterior, y la red puede dibujar fronteras tan complicadas como haga falta. Lo que lo permite es la no linealidad entre capas: sin activaciones, cualquier pila de capas equivale a una sola. Una red neuronal es una composición de funciones simples, con miles de parámetros que el entrenamiento ajusta.

## Pruébate

### Pruébate

- **¿Qué papel cumple el sesgo en una neurona?**
  Respuesta: Corre el punto de decisión: suma un valor fijo a la suma ponderada, de modo que la neurona puede activarse aunque las entradas sean pequeñas, o exigir más antes de hacerlo. Geométricamente, desplaza la recta frontera sin girarla.
- **¿Por qué una sola neurona no puede calcular el XOR?**
  Respuesta: Porque su frontera es una recta, y los casos del XOR están cruzados: (0,1) y (1,0) dan 1, y (0,0) y (1,1) dan 0. Ninguna recta deja a los primeros de un lado y a los segundos del otro.
- **Si quitas todas las funciones de activación de una red de diez capas, ¿qué obtienes?**
  Respuesta: Una función lineal de las entradas, equivalente a una sola capa: la composición de funciones lineales es lineal. La frontera vuelve a ser una recta.
- **¿Cuántos parámetros tiene una red 196 → 64 → 10?**
  Respuesta: 196 × 64 + 64 = 12.608 en la capa oculta y 64 × 10 + 10 = 650 en la salida: 13.258 en total.
- **¿Qué garantiza el teorema del aproximador universal y qué no?**
  Respuesta: Garantiza que una red con una capa oculta y suficientes neuronas puede aproximar cualquier función continua. No dice cuántas neuronas hacen falta, ni cómo encontrar los pesos, ni que la red vaya a generalizar a datos nuevos.
- **¿Por qué se abandonó el escalón como activación?**
  Respuesta: Porque su pendiente es cero en casi todas partes: el entrenamiento por gradiente no recibe ninguna señal de hacia dónde corregir las capas ocultas.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Cómo guardaba sus pesos el Mark I Perceptron, si en 1958 no había memoria barata?
   Pista: busca «Mark I Perceptron potentiometers».
2. ¿Qué es la función *softplus* y qué relación tiene con ReLU?
   Pista: busca «softplus activation function».
3. ¿Qué dice el teorema de Kolmogorov-Arnold y por qué a veces se cita junto al aproximador universal?
   Pista: busca «Kolmogorov–Arnold representation theorem».
4. ¿Qué son Fashion-MNIST y EMNIST, y por qué se crearon si ya existía MNIST?
   Pista: busca «Fashion-MNIST Zalando why».
5. ¿Cuántas neuronas y sinapsis tiene un cerebro humano, y cuántos parámetros tienen los modelos de lenguaje más grandes publicados?
   Pista: busca «número de neuronas del cerebro humano» y compara con fuentes fechadas.

## Para saber más

### Para saber más

- [Deep Learning](https://www.deeplearningbook.org/) · el libro de Goodfellow, Bengio y Courville, gratuito en línea; el capítulo 6 trata las redes prealimentadas, en inglés
- [Neural networks](https://www.3blue1brown.com/topics/neural-networks) · la serie visual de 3Blue1Brown, que también usa dígitos escritos a mano, en inglés
- [TensorFlow Playground](https://playground.tensorflow.org/) · una red que se entrena en el navegador con datos de juguete como los del laboratorio, en inglés
- [A visual proof that neural nets can compute any function](http://neuralnetworksanddeeplearning.com/chap4.html) · el aproximador universal explicado con dibujos, del libro de Michael Nielsen, en inglés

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

---

# Aprender representaciones: autoencoders, VAE y GAN

*Una red no solo clasifica: también puede aprender a comprimir un dígito en dos números, a darse cuenta de que una casilla no se parece a nada que haya visto y a inventar dígitos que nadie escribió. Este capítulo recorre el autoencoder, el espacio latente, la detección de lo raro, el autoencoder variacional y las redes generativas antagónicas.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/aprendizaje-profundo/08-representaciones-y-generacion.html.

## El autoencoder: comprimir y reconstruir

Rosa Duarte llegó con una casilla impresa en la mano. Alguien había escrito una «X» grande donde iba el último dígito del teléfono. La red convolucional del capítulo 06 la había leído como un 4, con 93 % de confianza. «No se equivocó de número», dijo Paula Medina, «se equivocó de pregunta: le preguntamos qué dígito es, y una X no es ningún dígito». La capa softmax del capítulo 02 siempre reparte el 100 % entre las diez clases. No tiene una casilla para «esto no es un número».

Para detectar lo que no es un dígito, Paula necesita otra cosa: una red que aprenda cómo **es** un dígito normal, sin que nadie le diga cuál es cuál. Esa red existe y se llama autoencoder.

> **Imagínalo así.** Piensa en un dibujante de retratos hablados. El testigo no le entrega una foto: le describe la cara con unas pocas palabras («cara alargada, cejas gruesas, nariz ancha») y el dibujante la reconstruye. Si las palabras son pocas, el testigo tiene que elegir lo que más distingue a esa cara. Un autoencoder es el testigo y el dibujante a la vez, y aprende solo qué palabras conviene usar.

Un **autoencoder** (*autoencoder*, «codificador de sí mismo») es una red con dos mitades:

- El **codificador** (*encoder*) recibe los 196 píxeles de un dígito y los comprime en unos pocos números.
- Esos pocos números son el **código** o **representación latente** (*latent representation*). La capa que los produce es el **cuello de botella** (*bottleneck*): la parte más angosta de la red.
- El **decodificador** (*decoder*) toma el código y trata de dibujar otra vez los 196 píxeles. Su salida es la **reconstrucción** (*reconstruction*).

La red se entrena para que la reconstrucción se parezca lo más posible a la entrada. La pérdida mide, píxel por píxel, cuánto difieren: puede ser el error cuadrático medio o la entropía cruzada binaria del capítulo 02, que trata cada píxel como una probabilidad de tinta. Lo curioso es la respuesta correcta: es la misma imagen que entró. No hace falta que nadie etiquete nada. Por eso se dice que el autoencoder es **autosupervisado** (*self-supervised*): las etiquetas salen de los propios datos.

*Diagrama: **Un autoencoder, con un 3 real.** Se lee de izquierda a derecha. El codificador (196 → 256 → 64 → 2) comprime el 3 hasta dos números, el código. El decodificador (2 → 32 → 128 → 196) expande esos dos números hasta una imagen. La pérdida, abajo, compara la reconstrucción con la entrada. La reconstrucción sale borrosa: con solo dos números, la red guarda la forma general del 3 y pierde los detalles de ese trazo en particular.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/08-representaciones-y-generacion.html#08-diagrama-1))

¿Para qué sirve una red que devuelve lo mismo que recibe, y encima peor? La gracia está en el medio. Si el código tuviera 196 números, la red podría copiar cada píxel y no aprendería nada. Con 2 números no puede copiar: tiene que descubrir qué tienen en común los 3 y qué los separa de los 8, y guardar solo eso. El autoencoder de la figura tiene un cuello de botella de 2 números para que se pueda dibujar en un plano; los que se usan en la práctica tienen decenas o cientos.

Si el codificador y el decodificador fueran lineales, sin funciones de activación, el autoencoder aprendería lo mismo que el **análisis de componentes principales** (*principal component analysis*, PCA): las direcciones que conservan más varianza, que el capítulo 09 de [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html) explica a fondo. Con capas no lineales, el autoencoder puede seguir formas curvas que PCA aplasta. En 2006, Geoffrey Hinton y Ruslan Salakhutdinov mostraron en la revista *Science* que un autoencoder profundo reducía dígitos de MNIST a pocos números mucho mejor que PCA, y ese artículo ayudó a reavivar el interés por las redes profundas.

## El espacio latente: dígitos parecidos quedan cerca

Cada dígito que entra al codificador termina convertido en un punto: sus dos números son sus coordenadas en un plano. Ese plano es el **espacio latente** (*latent space*), «latente» porque no se ve en los datos: lo inventa la red. Paula codificó 600 dígitos de prueba de MNIST (la base de LeCun, Cortes y Burges, de 1998), 60 de cada uno, y los pintó con un color por dígito. Nadie le dijo al autoencoder qué dígito era cada uno, y aun así los 1 quedaron juntos, los 0 en otra zona y los 4 cerca de los 9.

> **Imagínalo así.** En un supermercado nadie te explica el criterio, pero los productos parecidos están cerca: las pastas junto a las salsas, los detergentes lejos de las frutas. Si caminas desde las pastas hacia los cereales, pasas por pasillos que tienen algo de cada uno. El espacio latente es el plano del supermercado que la red armó para los dígitos.

Que dígitos parecidos queden cerca es lo que hace útil al código. Una **representación** (*representation*) es justamente eso: una forma de describir los datos con números en la que las distancias significan algo. Con ella se puede buscar «casillas parecidas a esta», agrupar escrituras, o detectar las que no se parecen a ninguna. El mismo principio, llevado a palabras y frases, son los **embeddings** (*embeddings*, «incrustaciones») de los modelos de lenguaje.

El decodificador funciona también al revés de como se entrenó: si eliges un punto cualquiera del plano, dibuja el dígito que corresponde a ese lugar. Así se puede caminar en línea recta desde el centro de los 3 hasta el centro de los 8 y ver la transformación paso a paso.

> **Laboratorio interactivo: Recorre el espacio latente de dos dimensiones y mira cómo un 3 se convierte en un 8**
>
> Seiscientos dígitos de prueba ubicados según su código, con el decodificador del autoencoder corriendo en la página. Mueve el control «Recorrido entre los dos» y mira la tira de nueve pasos: ¿en qué paso el 3 deja de ser 3? Después arrastra el punto por el plano hasta una zona vacía, lejos de todos los colores, y mira qué dibuja. Repite todo con el botón «Autoencoder variacional (VAE)» y compara la forma de la nube y lo que sale en los huecos.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/08-representaciones-y-generacion.html#08-lab-1

En el autoencoder, la nube tiene forma de brazos que se abren desde el centro, y entre los brazos hay mucho espacio vacío. Al pasar del 3 al 8, el recorrido atraviesa a veces una zona de 5 o de 9: en línea recta, el camino puede cruzar el barrio de otro dígito. Y si el punto cae en un hueco, el decodificador inventa manchas que no se parecen a nada, porque ningún dígito de entrenamiento cayó ahí y nada le enseñó qué dibujar. Ese defecto es el que corrige el autoencoder variacional, dos secciones más abajo.

## Autoencoders para detectar anomalías

Volvamos a la X de Rosa. Un autoencoder entrenado solo con dígitos aprendió a reconstruir bien lo que se parece a un dígito. Si le llega algo distinto, lo comprime en el mismo código pensado para dígitos y la reconstrucción sale mal. El **error de reconstrucción** (*reconstruction error*), el error cuadrático medio entre la entrada y la salida, se convierte en una medida de rareza: bajo para lo conocido, alto para lo desconocido.

> **Imagínalo así.** Un mesero que lleva diez años en el mismo restaurante repite cualquier pedido de la carta sin anotar. Si un cliente pide algo que no está en la carta, el mesero lo repite mal: le falta el molde. Su dificultad para repetir el pedido te dice que el pedido es raro, aunque él no sepa qué es.

Paula entrenó un segundo autoencoder, más grande (196 → 128 → 8 → 128 → 196), con los 60.000 dígitos de entrenamiento de MNIST. Midió su error en 200 dígitos de prueba: la mediana es 0,013 y el 99 % queda por debajo de 0,034. Eso es «lo normal». Después le pasó ocho cosas que no son dígitos, dibujadas a mano: una A, una K, una W, una estrella, una carita, un numeral, un garabato y una marca de verificación. Siete tienen un error entre 0,039 y 0,066, por encima de casi todos los dígitos. La marca de verificación da 0,018: para el autoencoder, un trazo en forma de V se parece demasiado a un 7 o a un 1.

Para decidir hay que fijar un **umbral** (*threshold*): toda casilla con más error que el umbral se marca como rara. Es la misma negociación que el umbral de un clasificador. Un umbral bajo atrapa más rarezas, pero también marca dígitos normales de trazo poco común: las **falsas alarmas** (*false alarms*). Uno alto deja pasar menos dígitos buenos a revisión, pero se le escapan más rarezas. Fijarlo en el percentil 99 de los dígitos normales significa aceptar que 1 de cada 100 casillas buenas vaya a revisión.

> **Laboratorio interactivo: Un autoencoder que marca como anómalos los dígitos que no se parecen a los que vio**
>
> El autoencoder de 8 números del texto, corriendo en la página. Pulsa «Algo que no es un dígito» varias veces y mira la reconstrucción y el mapa del error: ¿dónde se equivoca? Pulsa «Un dígito de MNIST» y compara. Dibuja tú una letra, un número o un garabato. Por último, baja el umbral del percentil 99 al 90 y mira cuántas falsas alarmas aparecen y cuántas rarezas atrapa.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/08-representaciones-y-generacion.html#08-lab-2

Esta idea, aprender lo normal y medir cuánto se aparta cada caso, es la base de muchos sistemas de inspección. La detección de anomalías con métodos clásicos (*Isolation Forest*, LOF, SVM de una clase) está en el capítulo 09 de [Aprendizaje automático](https://aaramirez.github.io/aprendizaje-estadistico/temario.html); el autoencoder agrega la capacidad de trabajar directo sobre los píxeles de una imagen.

> **Un caso real.** En 2019, la empresa alemana de visión artificial MVTec publicó MVTec AD, un conjunto de datos público para detectar defectos en piezas industriales: más de 5.000 imágenes de 15 tipos de objetos y texturas (tornillos, cables, alfombras, avellanas, frascos). Su rasgo central es que el entrenamiento tiene solo piezas sin defectos; los rayones, roturas y manchas aparecen únicamente en las imágenes de prueba. Es la situación real de una fábrica: las piezas buenas sobran y los defectos son pocos y variados. Los autoencoders fueron de los primeros métodos evaluados con ese conjunto, y el error de reconstrucción sirve además para dibujar dónde está el defecto, como el mapa del laboratorio.

Dos cuidados antes de usarlo. Un autoencoder demasiado potente aprende a reconstruir casi cualquier cosa, también lo raro, y deja de servir como detector; el cuello de botella tiene que ser lo bastante angosto. Y, al revés, lo que se parezca a un dígito pasará como normal aunque no lo sea, como la marca de verificación. Una variante útil es el **autoencoder de eliminación de ruido** (*denoising autoencoder*), de Pascal Vincent y otros (2008): se le muestra la imagen con ruido y se le pide reconstruir la limpia, lo que lo obliga a aprender la forma de los dígitos y no los píxeles sueltos.

## VAE: un espacio latente del que se puede muestrear

El autoencoder aprende un código útil, pero su espacio latente tiene huecos: no se puede elegir un punto al azar y esperar un dígito. En 2013, Diederik Kingma y Max Welling propusieron una forma de llenarlo: el **autoencoder variacional** (*variational autoencoder*, VAE).

> **Imagínalo así.** Un autoencoder guarda cada libro en un estante exacto, y los estantes vacíos entre libros no tienen nada. Un VAE guarda cada libro «más o menos por esta zona», con un margen, y además le pide al bibliotecario que use solo la parte central de la sala. Como los márgenes se superponen y todo está apretado en el centro, no quedan estantes vacíos: cualquier lugar de la zona central tiene algo que se parece a un libro.

El VAE cambia dos cosas:

1. **El codificador no da un punto, da una nube.** Para cada imagen entrega una **media** $\mu$ (dónde está la nube) y una **desviación** $\sigma$ (qué tan ancha es). El código se elige al azar dentro de esa nube: $z = \mu + \sigma \cdot \varepsilon$, donde $\varepsilon$ es un número al azar de una normal estándar. Escribirlo así se llama el **truco de la reparametrización** (*reparameterization trick*): deja el azar en $\varepsilon$, afuera de la red, para que el gradiente pueda pasar por $\mu$ y $\sigma$ con la retropropagación del capítulo 03.
2. **La pérdida tiene dos términos.** Uno es la reconstrucción, como antes. El otro es la **divergencia de Kullback-Leibler** (*Kullback-Leibler divergence*, KL), que mide cuánto se aparta la nube de cada imagen de una normal estándar centrada en (0; 0). Ese término castiga las nubes muy angostas y las que se van lejos del centro.

El resultado es un tira y afloja. La reconstrucción quiere nubes chicas y separadas, para no confundir un 3 con un 8. El término KL las quiere anchas y en el centro. El equilibrio es un espacio latente compacto, sin huecos, en el que los dígitos se reparten dentro de un círculo y se tocan en los bordes.

*Diagrama: **El espacio latente de un autoencoder y el de un VAE.** Los puntos son los códigos reales de los 600 dígitos de prueba del laboratorio, con un color por dígito. A la izquierda, el autoencoder: brazos separados y mucho vacío entre ellos. A la derecha, el VAE: los mismos dígitos llenan un círculo alrededor de (0; 0), la zona que marca la línea punteada de la normal estándar. En el VAE, un punto elegido al azar dentro del círculo se decodifica como un dígito.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/08-representaciones-y-generacion.html#08-diagrama-2))

Esa es la diferencia que importa: del espacio latente de un VAE se puede **muestrear** (*sample*). Se elige un punto al azar de una normal estándar, se lo pasa por el decodificador y sale un dígito nuevo, que no estaba en los datos. El VAE es un **modelo generativo** (*generative model*): aprendió de dónde salen los dígitos, no solo a reconocerlos. Su debilidad conocida son las imágenes algo borrosas, porque el promedio de varias formas posibles queda difuso. En el laboratorio anterior se ve: los dígitos del VAE son un poco más suaves que los del autoencoder, pero no hay manchas en ningún lugar del círculo.

### Práctica (en la terminal): Un autoencoder y un VAE con los 60.000 dígitos

Vas a entrenar un autoencoder con un código de 2 números y después un VAE con el mismo tamaño, y a guardar dos imágenes de cada uno: dónde cae cada dígito en el plano y qué dibuja el decodificador en una rejilla de puntos. Entra a `digitos`, activa el entorno e instala matplotlib para los dibujos. PyTorch ya quedó instalado en el capítulo 06; si no, la línea del capítulo 06 lo instala.

```
# Windows
cd $HOME\digitos
.venv\Scripts\activate
pip install matplotlib

# macOS y Linux
cd ~/digitos
source .venv/bin/activate
pip install matplotlib
```

1. Guarda este programa como `autoencoder.py` dentro de `digitos`. Lee los datos de `datos/mnist.npz`, el archivo del capítulo 01:

```
"""Autoencoder (o VAE) con un espacio latente de 2 números, entrenado con MNIST (capítulo 08).
Uso: python autoencoder.py        (autoencoder)
     python autoencoder.py vae    (autoencoder variacional)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VAE = len(sys.argv) > 1 and sys.argv[1] == "vae"
torch.manual_seed(42)
d = np.load("datos/mnist.npz")                                  # el archivo del capítulo 01
x_ent = torch.tensor(d["x_train"], dtype=torch.float32).div(255).view(-1, 784)   # valores de 0 a 1
x_pru = torch.tensor(d["x_test"][:3000], dtype=torch.float32).div(255).view(-1, 784)
y_pru = d["y_test"][:3000]
cargador = torch.utils.data.DataLoader(x_ent, batch_size=128, shuffle=True)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.codificador = nn.Sequential(nn.Linear(784, 256), nn.ReLU(),
                                         nn.Linear(256, 4 if VAE else 2))
        self.decodificador = nn.Sequential(nn.Linear(2, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())

    def codificar(self, x):
        h = self.codificador(x)
        return (h[:, :2], h[:, 2:]) if VAE else (h, None)     # VAE: media y log-varianza

    def forward(self, x):
        media, logvar = self.codificar(x)
        z = media
        if VAE and self.training:                             # truco de la reparametrización
            z = media + torch.randn_like(media) * torch.exp(0.5 * logvar)
        return self.decodificador(z), media, logvar

modelo = Autoencoder()
opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)
for epoca in range(1, 6):
    modelo.train()
    total = 0.0
    for x in cargador:
        rec, media, logvar = modelo(x)
        perdida = F.binary_cross_entropy(rec, x, reduction="sum") / len(x)   # reconstrucción
        if VAE:   # divergencia KL: acerca cada código a una normal estándar
            perdida = perdida + (-0.5 * (1 + logvar - media ** 2 - logvar.exp()).sum(1)).mean()
        opt.zero_grad()
        perdida.backward()
        opt.step()
        total += perdida.item() * len(x)
    print(f"época {epoca}: pérdida {total / len(x_ent):.1f}")

# 1. Dónde cae cada dígito de prueba en el plano latente
modelo.eval()
with torch.no_grad():
    media, _ = modelo.codificar(x_pru)
    rec, _, _ = modelo(x_pru)
nombre = "vae" if VAE else "ae"
plt.figure(figsize=(6, 5))
plt.scatter(media[:, 0], media[:, 1], c=y_pru, cmap="tab10", s=4)
plt.colorbar(ticks=range(10))
plt.title("Espacio latente: " + ("VAE" if VAE else "autoencoder"))
plt.savefig(f"latente_{nombre}.png", dpi=110, bbox_inches="tight")

# 2. Lo que dibuja el decodificador en una rejilla de 15 x 15 puntos del plano
lo, hi = media.quantile(0.02, dim=0), media.quantile(0.98, dim=0)
gx, gy = torch.linspace(lo[0], hi[0], 15), torch.linspace(hi[1], lo[1], 15)
z = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1).reshape(-1, 2)
with torch.no_grad():
    img = modelo.decodificador(z).view(15, 15, 28, 28).permute(0, 2, 1, 3).reshape(15 * 28, 15 * 28)
plt.figure(figsize=(6, 6))
plt.imshow(img, cmap="gray_r")
plt.axis("off")
plt.savefig(f"rejilla_{nombre}.png", dpi=110, bbox_inches="tight")

# 3. Los dígitos de prueba que peor se reconstruyen: candidatos a «raros»
error = ((rec - x_pru) ** 2).mean(1)
peores = error.argsort(descending=True)[:8]
print("error de reconstrucción: mediana", round(error.median().item(), 4), "· los 8 peores:",
      [round(error[i].item(), 3) for i in peores], "· etiquetas:", y_pru[peores.numpy()].tolist())
print(f"Guardados latente_{nombre}.png y rejilla_{nombre}.png")
```

2. Córrelo dos veces, primero como autoencoder y después como VAE. Cada corrida tarda unos minutos en un portátil:

```
# Windows
python autoencoder.py
python autoencoder.py vae

# macOS y Linux
python3 autoencoder.py
python3 autoencoder.py vae
```

3. Abre `latente_ae.png` y `latente_vae.png` uno al lado del otro, y después `rejilla_ae.png` y `rejilla_vae.png`.

**Qué observar:** la pérdida del autoencoder baja de unos 186 a 153 en cinco épocas, y la del VAE de 196 a 161; la del VAE es más alta porque suma el término KL. En `latente_ae.png` los dígitos forman brazos de tamaños muy distintos, con los 1 estirados en una cola larga y espacio vacío alrededor; en `latente_vae.png` ocupan una nube compacta entre −4 y 4 en cada eje, con los 1 en un costado y los demás apretados en el centro. En la rejilla del autoencoder, unos pocos dígitos (el 7 y el 1) se quedan con casi todo el plano y en las esquinas aparecen trazos raros; en la del VAE, cada dígito se transforma suavemente en su vecino: el 0 en 9 y en 1, el 3 en 8 y en 7. Los dígitos que peor se reconstruyen son sobre todo 2 y 0 de trazo poco común: los candidatos naturales a revisión. Cada corrida tarda de uno a cinco minutos, según el procesador. Con otra versión de PyTorch, las cifras pueden variar en el último decimal y la nube puede salir girada o reflejada: la orientación del plano no significa nada, lo que importa es quién queda cerca de quién.

## GAN: un generador y un discriminador que compiten

El VAE inventa dígitos, pero borrosos. En 2014, Ian Goodfellow y sus colegas de la Universidad de Montreal propusieron otra forma de generar, que no mide la diferencia con una imagen concreta: la **red generativa antagónica** (*generative adversarial network*, GAN).

> **Imagínalo así.** Un falsificador de billetes y un perito del banco central. Al principio el falsificador es torpe y el perito lo descubre con facilidad. Cada vez que lo descubren, el falsificador aprende qué lo delató y mejora. Cada vez que se le escapa un billete falso, el perito aprende a mirar con más cuidado. Si los dos siguen aprendiendo, al final los billetes falsos son tan buenos que el perito no puede hacer más que adivinar.

Una GAN tiene dos redes que se entrenan juntas:

- El **generador** (*generator*) recibe un puñado de números al azar, el **ruido** (*noise*), y devuelve una imagen. Al principio produce manchas.
- El **discriminador** (*discriminator*) recibe una imagen y devuelve la probabilidad de que sea real. Es un clasificador binario como la neurona del capítulo 01.

El entrenamiento alterna dos pasos. En el primero, el discriminador ve un minilote de dígitos reales con la respuesta «real» y uno de imágenes del generador con la respuesta «falsa», y mejora en distinguirlas. En el segundo, el generador produce imágenes nuevas y se las muestra al discriminador con la respuesta «real»: quiere engañarlo. El gradiente de ese error atraviesa al discriminador sin cambiarlo y llega a los pesos del generador, que se corrigen para que sus imágenes parezcan más reales. El generador nunca ve un dígito de MNIST: aprende solo por lo que le dice el discriminador.

*Diagrama: **El ciclo de entrenamiento de una GAN.** Arriba, las piezas: el ruido entra al generador, que produce una imagen falsa; el discriminador recibe esa imagen o una real y devuelve la probabilidad de que sea real. Abajo, los dos pasos que se alternan en cada minilote. La flecha punteada ámbar es el gradiente del paso 2: sale de la pérdida, atraviesa al discriminador sin modificarlo y corrige al generador.* ([ver el diagrama](https://aaramirez.github.io/aprendizaje-profundo/08-representaciones-y-generacion.html#08-diagrama-3))

Las dos pérdidas no bajan juntas hacia cero, como en las redes de los capítulos anteriores: lo que gana una lo pierde la otra. Si el generador fuera perfecto, el discriminador no podría hacer más que adivinar con 50 % de probabilidad, y su pérdida de entropía cruzada quedaría en ln 2 ≈ 0,69 por imagen. En la práctica, las curvas oscilan y se estabilizan cerca de ese empate. Por eso entrenar una GAN tiene fama de delicado. Sus dos problemas clásicos:

- **Colapso de modos** (*mode collapse*): el generador encuentra una imagen que engaña al discriminador y la repite para cualquier entrada. Produce siempre el mismo «dígito», o solo dos o tres. Los datos tienen muchos **modos** (*modes*), zonas donde se concentran los ejemplos (los diez dígitos), y el generador cubre solo algunos.
- **Inestabilidad** (*instability*): si una red se adelanta demasiado a la otra, el gradiente que le llega al generador deja de ser útil y el entrenamiento se desarma.

> **Laboratorio interactivo: Una GAN en cámara lenta: las muestras del generador época por época**
>
> Dos GAN. La de juguete entrena aquí: los datos reales son ocho manchas en círculo, el generador produce puntos y el fondo muestra qué opina el discriminador. Pulsa «Entrenar» y mira cómo los puntos rojos persiguen a las manchas mientras el fondo cambia; anota cuántas manchas cubre al final. Prueba la tasa de aprendizaje más alta y reinicia. Después pasa a «Dígitos: época por época», una GAN de dígitos entrenada en PyTorch, y mueve la época de 0 a 30: busca el colapso de modos en las primeras.
>
> Se usa en la página: https://aaramirez.github.io/aprendizaje-profundo/08-representaciones-y-generacion.html#08-lab-3

En la GAN de dígitos del laboratorio, las épocas 1 y 2 muestran el colapso de modos en estado puro: dieciséis entradas al azar distintas producen la misma mancha. Recién en la época 3 las salidas se diferencian, hacia la 8 empiezan a leerse números y hacia la 30 casi todos parecen escritos a mano, aunque ninguno es copia de un dígito de MNIST.

Las GAN dominaron la generación de imágenes entre 2015 y 2021. La arquitectura DCGAN (Alec Radford, Luke Metz y Soumith Chintala, 2015) mostró que generador y discriminador convolucionales entrenaban de forma estable, y la familia StyleGAN, de NVIDIA (2019), generó caras de personas que no existen, con un realismo que hizo famoso el sitio «This Person Does Not Exist». Esa misma capacidad abrió el problema de los **deepfakes** (videos e imágenes falsas de personas reales), que se trata en el curso de [IA responsable](https://aaramirez.github.io/ia-responsable/temario.html).

> **En la práctica.** **Un filtro antes del lector.** Paula le propuso a Simón Arce un paso nuevo en el flujo de las casillas: antes de que la red convolucional diga qué dígito es, el autoencoder mide el error de reconstrucción, y toda casilla por encima del percentil 99 va directo al equipo de Rosa, aunque el clasificador esté seguro. Rosa juntó 40 casillas raras de los últimos meses (letras, tachones, firmas que invadieron la casilla, manchas de tinta) para probar el umbral. Bruno Salgado preguntó si el código de 8 números servía también para otra cosa; Paula le mostró que, buscando los códigos más cercanos, aparecían casillas escritas por la misma mano en distintos formularios. Simón decidió empezar solo con el filtro. Las GAN quedaron para más adelante, como una forma de generar casillas de práctica para los transcriptores nuevos.

## Los modelos de difusión y los embeddings de texto están en Modelos de IA

Las imágenes generadas que hoy ves en todas partes no salen de una GAN sino de un **modelo de difusión** (*diffusion model*): una red que aprende a quitar ruido de una imagen de a poco, y que genera partiendo de ruido puro y limpiándolo en muchos pasos. Desde 2021 superaron a las GAN en calidad y variedad, y en 2022 llegaron al público con sistemas como Stable Diffusion y DALL·E 2. Muchos trabajan además dentro del espacio latente de un autoencoder, para no limpiar millones de píxeles. Y la idea de representación de este capítulo, llevada a palabras, frases y documentos, son los embeddings de texto con que trabajan los modelos de lenguaje. Las dos cosas se explican en [Modelos de IA](https://aaramirez.github.io/modelos-de-ia/temario.html).

## La idea clave

Una red puede aprender una representación compacta de los datos sin que nadie los etiquete. El autoencoder lo logra obligando a pasar cada imagen por un cuello de botella y a reconstruirla del otro lado; en su espacio latente, los dígitos parecidos quedan cerca. El error de reconstrucción mide qué tan conocida le resulta una entrada y sirve para detectar lo raro, con un umbral que reparte falsas alarmas y rarezas que se escapan. El VAE convierte cada código en una nube y la empuja hacia una normal estándar, de modo que el espacio latente no tiene huecos y se puede muestrear. La GAN genera de otra forma: un generador y un discriminador que compiten hasta que lo falso no se distingue de lo real. Esa representación sirve para buscar, para detectar y para generar.

## Pruébate

### Pruébate

- **¿Por qué un autoencoder con un código de 196 números no serviría para nada si la entrada tiene 196 píxeles?**
  Respuesta: Porque podría copiar cada píxel en el código y reconstruir perfecto sin aprender nada sobre la forma de los dígitos. El cuello de botella angosto es lo que lo obliga a quedarse con lo esencial.
- **¿Por qué se dice que el autoencoder es autosupervisado?**
  Respuesta: Porque la respuesta correcta de cada ejemplo es la propia entrada: la etiqueta sale de los datos y nadie tiene que anotar nada.
- **Un autoencoder de dígitos reconstruye una casilla con un error de 0,05, y el 99 % de los dígitos normales tiene menos de 0,034. ¿Qué harías con esa casilla y por qué?**
  Respuesta: Mandarla a revisión: supera el umbral del percentil 99, así que se parece menos a un dígito que el 99 % de los dígitos normales, aunque el clasificador le asigne un número con confianza.
- **¿Qué dos cambios hacen del autoencoder un VAE, y qué consigue cada uno?**
  Respuesta: El codificador da una media y una desviación (una nube) en lugar de un punto, y la pérdida suma el término KL, que empuja cada nube hacia una normal estándar. Juntos llenan el espacio latente sin huecos, y así se puede elegir un punto al azar y decodificarlo como un dígito nuevo.
- **En una GAN, ¿qué pasa con los pesos del discriminador durante el paso del generador?**
  Respuesta: No cambian: el gradiente lo atraviesa para llegar al generador, pero solo se actualizan los pesos del generador.
- **Una GAN de dígitos produce el mismo 1 para cualquier ruido de entrada. ¿Cómo se llama el problema?**
  Respuesta: Colapso de modos: el generador encontró una salida que engaña al discriminador y cubre un solo modo de los datos en lugar de los diez dígitos.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Por qué la divergencia de Kullback-Leibler no es simétrica, y qué cambia si se invierte el orden de las dos distribuciones?
   Pista: busca «KL divergence asymmetry forward reverse».
2. ¿Qué es un autoencoder disperso (*sparse autoencoder*) y por qué hoy se usa para estudiar qué representan las neuronas de un modelo de lenguaje?
   Pista: busca «sparse autoencoder interpretability».
3. ¿Qué mide la distancia de Fréchet de Inception (FID) y por qué se usa para comparar modelos generativos?
   Pista: busca «Fréchet Inception Distance».
4. ¿Qué es una GAN condicional y cómo se le pide que genere un dígito concreto, por ejemplo un 7?
   Pista: busca «conditional GAN Mirza Osindero 2014».
5. ¿Qué propone la GAN de Wasserstein (WGAN) para que el entrenamiento sea más estable?
   Pista: busca «Wasserstein GAN Arjovsky 2017».

## Para saber más

### Para saber más

- [Deep Learning, capítulo 14: Autoencoders](https://www.deeplearningbook.org/contents/autoencoders.html) · el libro de Goodfellow, Bengio y Courville; el capítulo 20 trata los modelos generativos, en inglés
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) · el artículo de Kingma y Welling que presentó el VAE, en inglés
- [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) · el artículo de Goodfellow y otros que presentó las GAN, en inglés
- [DCGAN Tutorial](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html) · el tutorial oficial de PyTorch que entrena una GAN convolucional con caras, en inglés
- [MNIST en Hugging Face](https://huggingface.co/datasets/ylecun/mnist) · la base de dígitos de LeCun, Cortes y Burges que usan los laboratorios, en inglés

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
