"""Entrena el detector de material y el clasificador de movimiento y los deja en web/models/.

    uv run python train.py      # entrenamiento completo
    uv run python train.py 1    # 1 época, para comprobar que arranca
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from wod import EQUIPMENT, WIN, mlp_json, pose_features

OUT = Path("web/models")


def detector(epochs):
    from rfdetr import RFDETRNano  # Nano por velocidad en el móvil; RFDETRSmall si se queda corto
    RFDETRNano().train(dataset_dir="data/coco", epochs=epochs, batch_size=4, grad_accum_steps=4, lr=1e-4,
                       output_dir="out/rfdetr")
    m = RFDETRNano.from_checkpoint("out/rfdetr/checkpoint_best_total.pth", trust_checkpoint=True)
    # ponytail: ONNX fp32; probar quantization="int8" si pesa demasiado para el móvil
    m.export(output_dir=str(OUT), output_name="detector")
    return {"classes": m.class_names, "resolution": m.model_config.resolution}


def movement():
    X, y = [], []
    for f in sorted(Path("data/windows").glob("*.npz")):
        d = np.load(f)
        for i, lab in enumerate(d["labels"]):
            kp = d["kp"][i * WIN:(i + 1) * WIN]
            if lab and (~np.isnan(kp[:, 23, 0])).mean() >= 0.5:  # misma regla que poseFeatures en JS
                X.append(pose_features(kp, d["equip"][i]))
                y.append(lab)
    scaler = StandardScaler().fit(X)
    clf = MLPClassifier((128,), max_iter=500, early_stopping=True, random_state=0).fit(scaler.transform(X), y)
    print(f"movimiento: {len(y)} ventanas, {len(clf.classes_)} clases, acierto en validación interna "
          f"{clf.best_validation_score_:.2f}")
    return mlp_json(scaler, clf)


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"version": int(time.time()), "equipment": EQUIPMENT, "detector": detector(epochs), "movement": movement()}
    (OUT / "meta.json").write_text(json.dumps(meta))
