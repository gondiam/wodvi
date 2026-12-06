# WodVi

Graba tu serie de CrossFit con el móvil y WodVi te dice qué ejercicio has hecho, cuántas repeticiones, a qué ritmo, en qué reps se rompió la técnica y cómo te fuiste cansando. Sirve para halterofilia, gimnásticos y hyrox. Todo se calcula dentro del móvil, el vídeo no sale de él y no hace falta servidor.

## Cómo funciona

```
vídeo ─► pose (MediaPipe) ──────────────────┐
      └► material (RF-DETR Nano en ONNX) ───┼─► movimiento cada 2 s (MLP sobre la pose y el material)
                                            └─► reps, técnica, fatiga y trayectoria de barra (reglas)
                                                  └─► tabla + reporte redactado por Gemma 3 1B (WebLLM)
```

Los modelos se entrenan una vez en un Mac y nadie etiqueta nada a mano. SAM 3 propone cajas de material a partir de texto ("kettlebell", "sled"…), Qwen3-VL corriendo en local con Ollama descarta las cajas malas y confirma que cada vídeo muestra el movimiento por el que se buscó (los tramos en que el atleta está quieto quedan como `other`), y con eso se entrenan RF-DETR Nano y un MLP pequeño sobre la pose.

La técnica no la juzga una IA sino reglas sobre los ángulos de la pose, agrupadas por familia de movimiento. En sentadillas mira si la cadera baja de la rodilla, en movimientos por encima de la cabeza el bloqueo de codos, en peso muerto, cargadas y swings la extensión de cadera, y en dominadas si la barbilla supera las manos y si los brazos se estiran abajo. Los umbrales están en `THRESH` de `web/analysis.js` y se calibran con vídeos reales. El LLM solo redacta a partir de esos números.

## Usar la app

Hace falta un móvil con navegador reciente. Con WebGPU y `shader-f16` (Safari en iOS 26 o Chrome actual en Android) el detector va rápido y sale el reporte redactado; sin eso funciona igual, más lento y solo con la tabla. La primera vez se descargan los modelos (unos 0,8 GB contando la IA del reporte, que pide permiso antes), y a partir de ahí WodVi funciona sin cobertura.

Para que el análisis sea fiable hay que grabar de lado, con el cuerpo entero en el plano, el móvil apoyado y una sola persona en el vídeo.

## Entrenar los modelos

Antes hay que aceptar la licencia de `facebook/sam3` en Hugging Face e iniciar sesión con `hf auth login`, descargar el VLM juez con `ollama pull qwen3-vl:8b-instruct` y poner en `data/videos.tsv` los vídeos de entrenamiento, una línea por vídeo con el movimiento y la URL separados por un tabulador.

```sh
uv sync
uv run python test_parity.py   # el check del repo
uv run python label.py 20      # prueba: 20 frames, revisar out/preview/
uv run python label.py         # etiquetado completo; se puede cortar y reanudar
uv run python train.py 1       # 1 época para ver que arranca
uv run python train.py         # entrenamiento completo en el Mac (~4–5 h), deja todo en web/models/
kaggle/train.sh                # o el detector en una T4 de Kaggle (~1 h más la cola) y el resto en el Mac
```

El etiquetado se hace en el Mac, con SAM 3 en la GPU y el juez en Ollama, y con unos 140 vídeos tarda unas 7 h. El detector entrena unas 5 veces más rápido en Kaggle: `kaggle/train.sh` sube `data/coco` a un dataset privado, entrena allí con la cuota gratuita (30 h de GPU a la semana), baja el modelo y lo exporta en el Mac. Los frames de los vídeos del box también se suben, así que hace falta el permiso de quien salga en ellos.

## Probar y publicar

En el Mac basta con `cd web && python3 -m http.server` y abrir `http://localhost:8000` en Chrome. En el móvil hace falta HTTPS, así que `web/` se publica tal cual en GitHub Pages (en el plan gratuito el repo tiene que ser público). El detector se exporta cuantizado a int8 y pesa 34 MB, por debajo del límite de 100 MB por archivo de GitHub. La IA del reporte no se aloja aquí: WebLLM la descarga de Hugging Face.

## Límites conocidos

Analiza una sola persona por vídeo. La trayectoria de barra sale del detector a 5 fps y es aproximada. Los ángulos promedian los dos lados del cuerpo, y grabando de lado el brazo lejano se ve peor. El movimiento se decide por ventanas fijas de 2 s, así que las transiciones cortas se pierden.

## Datos y licencias

El repo no contiene vídeos ni frames: los de YouTube no se pueden redistribuir y en los de un box sale gente. SAM 3 se usa bajo la SAM License de Meta, RF-DETR, MediaPipe y Qwen3-VL bajo Apache 2.0, y Gemma 3 bajo los Gemma Terms of Use.
