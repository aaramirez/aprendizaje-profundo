---
titulo: "Aprender representaciones: autoencoders, VAE y GAN"
curso: "Aprendizaje profundo"
posicion: "Capítulo 08 de 10"
url: https://aaramirez.github.io/aprendizaje-profundo/08-representaciones-y-generacion.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
