# Siguientes pasos

Estado a 5 de diciembre de 2026. El código está completo y `test_parity.py` pasa. Meta aprobó el acceso a SAM 3. Hay 142 vídeos de YouTube en `data/videos.tsv`, de los que 137 están descargados, y el etiquetado completo está en marcha (termina de madrugada; progreso en `out/label.log`). El detector se exporta en int8 (34 MB) para que quepa en GitHub Pages. Qué grabar en el box está en `docs/grabaciones.md`.

Las grabaciones no pueden empezar hasta el miércoles 9 de diciembre, así que el plan se parte en dos.

## Antes del miércoles 9 (sin grabaciones)

- [ ] Comprobar que el etiquetado terminó bien: `grep -E "^\[|%" out/label.log | tail -3`.
- [ ] `kaggle/train.sh`: el detector entrena en una T4 de Kaggle (~1 h más la cola, que un sábado por la noche fue de 4,5 h) y el clasificador y la exportación, en el Mac. En el Mac sería `uv run python train.py`, unas 4–5 h con la GPU al máximo.
- [ ] Probar la app en Chrome del Mac (`cd web && python3 -m http.server`, luego `http://localhost:8000`) con un vídeo de YouTube que no esté en la lista de entrenamiento.
- [ ] Decidir si el repo `gondiam/wodvi` pasa a público, porque GitHub Pages gratis no publica repos privados (la alternativa es GitHub Pro).

## Desde el miércoles 9

- [ ] Grabar según `docs/grabaciones.md`: primero la prioridad 1 y las 3–4 series de prueba en `data/box/prueba/`.
- [ ] `uv run python label.py` (solo etiqueta lo nuevo) y `kaggle/train.sh`, si quienes salen en los vídeos aceptan que sus frames se suban a un dataset privado de Kaggle. Si no, `uv run python train.py` en el Mac.
- [ ] Publicar en GitHub Pages con un workflow de GitHub Actions que suba `web/` (Pages solo publica la raíz o `docs/`), con los modelos dentro del repo.
- [ ] Probar en un iPhone y un Android: instalar la app, primera carga con cobertura, modo avión y grabar una serie. Vigilar la velocidad y la memoria en el iPhone.
- [ ] Calibrar los umbrales de técnica (`THRESH` en `web/analysis.js`) y el conteo de reps con las series de prueba.

## Pendiente de decidir

- Si el repo se hace público y si el proyecto va al CV.
- Si algún día se monetiza, hay que reentrenar sin vídeos de YouTube y revisar las marcas CrossFit y HYROX y los términos de Gemma y SAM.
