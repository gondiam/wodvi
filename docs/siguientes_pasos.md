# Siguientes pasos

Estado a 5 de diciembre de 2026. El código está completo y `test_parity.py` pasa. Meta aprobó el acceso a SAM 3. Hay 142 vídeos de YouTube en `data/videos.tsv`, de los que 137 están descargados, y el etiquetado completo está en marcha (termina de madrugada; progreso en `out/label.log`). El detector se exporta en fp16 (61 MB) para que quepa en GitHub Pages. Qué grabar en el box está en `docs/grabaciones.md`.

Las grabaciones no pueden empezar hasta el miércoles 9 de diciembre, así que el plan se parte en dos.

## Antes del miércoles 9 (sin grabaciones)

- [x] Comprobar que el etiquetado terminó bien: `grep -E "^\[|%" out/label.log | tail -3`.
- [x] `kaggle/train.sh` (hecho el 6 de diciembre: mAP50:95 de 0,28 en validación): el detector entrena en una T4 de Kaggle (~1 h más la cola, que un sábado por la noche fue de 4,5 h) y el clasificador y la exportación, en el Mac. En el Mac sería `uv run python train.py`, unas 4–5 h con la GPU al máximo.
- [x] Probar la app en Chrome del Mac (`cd web && python3 -m http.server`, luego `http://localhost:8000`) con un vídeo de YouTube que no esté en la lista de entrenamiento.
- [ ] Decidir si el repo `gondiam/wodvi` pasa a público, porque GitHub Pages gratis no publica repos privados (la alternativa es GitHub Pro).

Al probar la app con un thruster con mancuerna (6 de diciembre) salió que el clasificador de movimiento no generaliza: 53 % en vídeos no vistos. Ahora el usuario elige el ejercicio y la detección automática queda como experimental. El detector pasó de int8 a fp16 porque en WebGPU el int8 era 30 veces más lento.

## Desde el miércoles 9

- [ ] Grabar según `docs/grabaciones.md`: primero la prioridad 1 y las 3–4 series de prueba en `data/box/prueba/`.
- [ ] `uv run python label.py` (solo etiqueta lo nuevo) y `kaggle/train.sh`, si quienes salen en los vídeos aceptan que sus frames se suban a un dataset privado de Kaggle. Si no, `uv run python train.py` en el Mac.
- [ ] Publicar en GitHub Pages con un workflow de GitHub Actions que suba `web/` (Pages solo publica la raíz o `docs/`), con los modelos dentro del repo.
- [ ] Probar en un iPhone y un Android: instalar la app, primera carga con cobertura, modo avión y grabar una serie. Vigilar la velocidad y la memoria en el iPhone.
- [ ] Volver a entrenar con las grabaciones y mirar el acierto en vídeos no vistos que imprime `train.py`; probar a quitar el material de las features. Si sube claramente del 53 %, la detección automática puede volver a ser la opción por defecto.
- [ ] Calibrar los umbrales de técnica (`THRESH` en `web/analysis.js`) y el conteo de reps con las series de prueba.

## Pendiente de decidir

- Reloj tipo WODProof: (A) añadir el reloj y las reps al vídeo ya analizado, o (B) grabar desde la app con el reloj en directo (AMRAP, EMOM, For Time, Tabata). La recomendación es B, empezando por For Time.

- Si el repo se hace público y si el proyecto va al CV.
- Si algún día se monetiza, hay que reentrenar sin vídeos de YouTube y revisar las marcas CrossFit y HYROX y los términos de SAM.
