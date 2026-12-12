---
titulo: "Tabla de contenido"
curso: "Aprendizaje profundo"
url: https://aaramirez.github.io/aprendizaje-profundo/temario.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
