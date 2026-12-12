---
titulo: "De la neurona a la red"
curso: "Aprendizaje profundo"
posicion: "Capítulo 01 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/01-de-la-neurona-a-la-red.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
