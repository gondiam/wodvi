# Vídeos que grabar en el box

Los vídeos grabados en el box son los mejores datos que puede tener WodVi, porque son exactamente lo que verá la app: un móvil apoyado en el suelo de un box real. Además cubren los movimientos que en YouTube casi no existen grabados de forma útil y, si algún día la app se monetiza, son los únicos que se pueden usar.

No hace falta grabarlo todo de golpe. Cualquier parte ayuda, y lo que más se nota es la prioridad 1.

## Cómo grabar

- El móvil apoyado, nunca en la mano, a la altura de la cadera y a unos 3–5 m.
- De lado, con el cuerpo entero y el material (barra, cajón, comba…) siempre dentro del plano.
- Una sola persona haciendo el ejercicio. Que pase gente por detrás no importa, pero nadie debe cruzarse por delante.
- Sin cámara lenta, sin zoom y sin filtros. Basta con 1080p a 30 fps; el 4K solo ocupa más.
- Entre 5 y 10 repeticiones. En los cíclicos (remo, ski, bike, comba, trineo, carry) de 30 a 60 s.
- Empieza a grabar 2–3 s antes de la primera rep y para 2–3 s después. Esos segundos quieto también sirven.
- Mejor varias personas y pesos distintos. Dos clips de dos personas valen más que dos de la misma.
- Pide permiso a quien salga. Los vídeos nunca entran en el repo, porque `data/` está en `.gitignore`, pero si entrenas en Kaggle algunos frames se suben a un dataset privado tuyo: cuéntales también eso.

## Dónde dejarlos

Pásalos al Mac (por AirDrop, por ejemplo) y suéltalos tal cual, sin renombrar, en la carpeta de su movimiento. Las carpetas ya están creadas con el nombre exacto que espera `label.py`.

```
data/box/
  wall ball/     IMG_1234.MOV, IMG_1240.MOV…
  thruster/
  …
  prueba/        series completas para la prueba final; no se usan para entrenar
```

Las variantes van a la carpeta del movimiento base: power snatch en `snatch`, power clean y hang clean en `clean`, chest-to-bar y las dominadas kipping o butterfly en `pull-up`, y split jerk o push jerk en `jerk`. El clean and jerk grábalo como dos clips separados (`clean` y `jerk`), porque si no, la app no sabe qué parte es cada uno.

Después basta con `uv run python label.py` (solo etiqueta lo nuevo) y `kaggle/train.sh`, o `uv run python train.py` para entrenar en el Mac.

## Prioridad 1: lo que YouTube no cubre bien (3 clips de cada)

| Carpeta | Por qué |
|---|---|
| `bike` | En YouTube casi todo son anuncios con cortes y planos del monitor |
| `handstand push-up` | Solo hay animaciones de CrossFit, ningún vídeo real útil |
| `pistol` | Solo variantes raras (dragon, a banco) o animaciones |
| `bar muscle-up` | Un vídeo real y una animación |
| `ring muscle-up` | Uno bueno; el otro es casi todo charla |
| `burpee` | Un vídeo real y una animación |
| `dumbbell snatch` | Un vídeo real y una animación |
| `sled pull` | Pocos, y con técnicas distintas; interesa el de HYROX con cuerda, mano sobre mano |
| `strict press` | Todos de frente, ninguno de lado |

## Prioridad 2: lo más habitual en un WOD (2 clips de cada)

**Halterofilia:** `snatch`, `clean`, `jerk`, `deadlift`, `back squat`, `front squat`, `overhead squat`, `thruster`, `push press`.

**Gimnásticos:** `pull-up`, `toes-to-bar`, `ring dip`, `rope climb`, `double-under`, `box jump`, `handstand walk`.

**HYROX y monoestructurales:** `row`, `ski`, `sled push`, `burpee broad jump`, `farmers carry`, `sandbag lunge`, `wall ball`, `kettlebell swing`.

En total son 27 clips de prioridad 1 y 48 de prioridad 2, unos 50 minutos de vídeo. Con un par de clips por sesión de box se completa en unas semanas.

## Prueba final (`data/box/prueba/`)

Graba 3 o 4 series reales completas, tal y como usarías la app. Estas no se usan para entrenar, así que sirven para ver si de verdad funciona.

1. Una de barra, por ejemplo thruster o clean. Sirve para comprobar la trayectoria de la barra y las reglas de técnica.
2. Una gimnástica, por ejemplo pull-up o toes-to-bar.
3. Una cíclica o de HYROX, por ejemplo wall ball o remo.
4. Opcional: una con cambio de ejercicio (10 wall balls seguidos de 10 box jumps) para ver si separa los bloques.

Apunta cuántas reps hiciste en cada una y cuáles te salieron mal. Es con lo que compararemos el reporte de la app.
