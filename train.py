"""Entrena el detector de material y el clasificador de movimiento y los deja en web/models/.

    uv run python train.py      # entrenamiento completo
    uv run python train.py 1    # 1 época, para comprobar que arranca
    uv run python train.py 0    # sin entrenar el detector: exporta out/rfdetr/, p. ej. el que deja kaggle/train.sh
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wod import EQUIPMENT, MERGE, WIN, mlp_json, pose_features

OUT = Path("web/models")


def detector(epochs):
    from rfdetr import RFDETRNano  # Nano por velocidad en el móvil; RFDETRSmall si se queda corto
    if epochs:  # mismos hiperparámetros en kaggle/run.py
        RFDETRNano().train(dataset_dir="data/coco", epochs=epochs, batch_size=4, grad_accum_steps=4, lr=1e-4,
                           output_dir="out/rfdetr")
    m = RFDETRNano.from_checkpoint("out/rfdetr/checkpoint_best_total.pth", trust_checkpoint=True)
    m.export(output_dir="out", output_name="detector")  # fp32, 108 MB: no cabe en GitHub (100 MB por archivo)
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    # fp16, 61 MB. Medido en Brave con WebGPU: 27 ms por frame, frente a 780 ms con int8, porque WebGPU no tiene
    # MatMulInteger y cada MatMul int8 caía a WASM. Sin WebGPU (WASM) va igual de lento que el int8, ~0,9 s.
    onnx.save(convert_float_to_float16(onnx.load("out/detector.onnx"), keep_io_types=True), OUT / "detector.onnx")
    return {"classes": m.class_names, "resolution": m.model_config.resolution}


def movement():
    X, y, video = [], [], []
    for f in sorted(Path("data/windows").glob("*.npz")):
        d = np.load(f)
        for i, lab in enumerate(d["labels"]):
            lab = MERGE.get(lab, lab)
            kp = d["kp"][i * WIN:(i + 1) * WIN]
            if lab and (~np.isnan(kp[:, 23, 0])).mean() >= 0.5:  # misma regla que poseFeatures en JS
                X.append(pose_features(kp, d["equip"][i]))
                y.append(lab)
                video.append(f.stem)
    scaler = StandardScaler().fit(X)
    clf = MLPClassifier((128,), max_iter=500, early_stopping=True, random_state=0).fit(scaler.transform(X), y)
    # La validación interna mezcla ventanas de los mismos vídeos y sale inflada (0,86 frente a 0,53 el 6-12-2026):
    # lo que cuenta es el acierto en vídeos que el modelo no ha visto.
    unseen = cross_val_score(make_pipeline(StandardScaler(), MLPClassifier((128,), max_iter=500, early_stopping=True,
                             random_state=0)), X, y, cv=GroupKFold(5), groups=video).mean()
    print(f"movimiento: {len(y)} ventanas, {len(clf.classes_)} clases, acierto en vídeos no vistos {unseen:.2f} "
          f"(diciendo siempre 'other': {y.count('other') / len(y):.2f})")
    return mlp_json(scaler, clf)


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"version": int(time.time()), "equipment": EQUIPMENT, "detector": detector(epochs), "movement": movement()}
    (OUT / "meta.json").write_text(json.dumps(meta))
