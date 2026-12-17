# WodVi

Graba tu serie de CrossFit con el móvil y WodVi te dice qué ejercicio has hecho, cuántas repeticiones, a qué ritmo, en qué reps se rompió la técnica y cómo te fuiste cansando. Sirve para halterofilia, gimnásticos y hyrox. Todo se calcula dentro del móvil, el vídeo no sale de él y no hace falta servidor.

## Cómo funciona

```
vídeo ─► pose (MediaPipe) ──────────────────┐
      └► material (RF-DETR Nano en ONNX) ───┼─► movimiento cada 2 s (MLP sobre la pose y el material)
                                            └─► reps, técnica, fatiga y trayectoria de barra (reglas)
                                                  └─► vista de análisis + reporte con frases fijas
```

Los modelos se entrenan una vez en un Mac y nadie etiqueta nada a mano. SAM 3 propone cajas de material a partir de texto ("kettlebell", "sled"…), Qwen3-VL corriendo en local con Ollama descarta las cajas malas y confirma que cada vídeo muestra el movimiento por el que se buscó (los tramos en que el atleta está quieto quedan como `other`), y con eso se entrenan RF-DETR Nano y un MLP pequeño sobre la pose.

La técnica no la juzga una IA sino reglas sobre los ángulos de la pose, agrupadas por familia de movimiento. En sentadillas mira si la cadera baja de la rodilla, en movimientos por encima de la cabeza el bloqueo de codos, en peso muerto, cargadas y swings la extensión de cadera, y en dominadas si la barbilla supera las manos y si los brazos se estiran abajo. Los umbrales están en `THRESH` de `web/analysis.js` y se calibran con vídeos reales. El reporte se escribe con frases fijas a partir de esos números, sin IA, así no inventa nada: Gemma 3 1B, que lo redactaba antes, se repetía en bucle e inventaba cifras.

## Usar la app

Hace falta un móvil con navegador reciente. Con WebGPU y `shader-f16` (Safari en iOS 26 o Chrome actual en Android) el detector va rápido; sin eso funciona igual, más lento. La primera vez se descargan los modelos: unos 15 MB, o unos 70 MB con un ejercicio con barra, que además necesita el detector de discos. Lo descargado queda guardado y WodVi funciona sin cobertura, así que antes de ir al box conviene analizar con cobertura un ejercicio con barra.

Para que el análisis sea fiable hay que grabar de lado, con el cuerpo entero en el plano, el móvil apoyado y una sola persona en el vídeo.

Antes de grabar se elige el ejercicio. Hay una opción para que lo detecte solo, pero en vídeos que no ha visto acierta el 53 % de las ventanas, poco más que el 40 % que se saca diciendo siempre "quieto", así que es experimental hasta que haya más vídeos de entrenamiento (`train.py` imprime esa cifra). Tras el análisis se ve el vídeo con el esqueleto y la trayectoria encima y, a su lado, un panel en directo con la velocidad, los ángulos de rodilla, cadera y codo y la última rep (tiempos, velocidad media y pico, y sus checks con la cifra medida). Debajo, la velocidad vertical y el ángulo de cadera en dos gráficas sincronizadas con el vídeo, con sus valores en el cabezal (o donde apunta el ratón) en una fila encima, y una tabla por rep con el ritmo, la velocidad media de subida y la técnica; tocar una rep o la gráfica lleva a ese momento. La velocidad sale en m/s a partir del diámetro del disco (45 cm) y, si no hay disco, del torso, y entonces es aproximada.

## Entrenar los modelos

Antes hay que aceptar la licencia de `facebook/sam3` en Hugging Face e iniciar sesión con `hf auth login`, descargar el VLM juez con `ollama pull qwen3-vl:8b-instruct` y poner en `data/videos.tsv` los vídeos de entrenamiento, una línea por vídeo con el movimiento y la URL separados por un tabulador.

```sh
uv sync
uv run python test_parity.py   # el check del repo; GitHub Actions lo pasa en cada push
uv run python label.py 20      # prueba: 20 frames, revisar out/preview/
uv run python label.py         # etiquetado completo; se puede cortar y reanudar
uv run python train.py 1       # 1 época para ver que arranca
uv run python train.py         # entrenamiento completo en el Mac (~4–5 h), deja todo en web/models/
kaggle/train.sh                # o el detector en una T4 de Kaggle (~1 h más la cola) y el resto en el Mac
```

El etiquetado se hace en el Mac, con SAM 3 en la GPU y el juez en Ollama, y con unos 140 vídeos tarda unas 7 h. El detector entrena unas 5 veces más rápido en Kaggle: `kaggle/train.sh` sube `data/coco` a un dataset privado, entrena allí con la cuota gratuita (30 h de GPU a la semana), baja el modelo y lo exporta en el Mac. Los frames de los vídeos del box también se suben, así que hace falta el permiso de quien salga en ellos.

## Probar y publicar

En el Mac basta con `cd web && python3 -m http.server` y abrir `http://localhost:8000` en Chrome. En el móvil hace falta HTTPS, así que cada push a `main` publica `web/` en GitHub Pages: https://gondiam.github.io/wodvi/. En el móvil, «Añadir a pantalla de inicio» la instala como app. Los modelos no están en git, sino en la release `modelos`, y el workflow los mete en la web al publicar. Tras reentrenar: `gh release upload modelos web/models/* --clobber && gh workflow run pages`.

## Límites conocidos

Analiza una sola persona por vídeo. La trayectoria de barra sale del detector a 5 fps y es aproximada. Los ángulos promedian los dos lados del cuerpo, y grabando de lado el brazo lejano se ve peor. El movimiento se decide por ventanas fijas de 2 s, así que las transiciones cortas se pierden.

## Datos y licencias

El repo no contiene vídeos ni frames: los de YouTube no se pueden redistribuir y en los de un box sale gente. SAM 3 se usa bajo la SAM License de Meta, RF-DETR, MediaPipe y Qwen3-VL bajo Apache 2.0.
