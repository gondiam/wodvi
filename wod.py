"""Shared by label.py, train.py and test_parity.py. pose_features is mirrored in web/analysis.js."""
import io
import re

import numpy as np

EQUIPMENT = [
    "barbell", "weight plate", "kettlebell", "dumbbell", "medicine ball", "rowing machine", "ski erg",
    "air bike", "sled", "plyo box", "gymnastic rings", "pull-up bar", "sandbag", "jump rope", "climbing rope",
]
MOVEMENTS = [  # también son los nombres de las carpetas de data/box/ (ver docs/grabaciones.md)
    # halterofilia
    "snatch", "clean", "jerk", "deadlift", "back squat", "front squat", "overhead squat", "thruster", "push press",
    "strict press",
    # gimnásticos
    "pull-up", "toes-to-bar", "bar muscle-up", "ring muscle-up", "handstand push-up", "handstand walk", "ring dip",
    "rope climb", "pistol", "double-under", "burpee", "box jump",
    # hyrox y monoestructurales
    "row", "ski", "bike", "sled push", "sled pull", "burpee broad jump", "farmers carry", "sandbag lunge",
    "wall ball", "kettlebell swing", "dumbbell snatch",
    "other",
]
# Con 2-5 vídeos por movimiento el clasificador no separa variantes casi iguales; "" = no se entrena con él.
# "clean and jerk" ya sale como clean y luego jerk en ventanas de 2 s, y corriendo el atleta se sale del plano.
MERGE = {"power snatch": "snatch", "power clean": "clean", "chest-to-bar": "pull-up", "clean and jerk": "", "run": ""}
VLM = "qwen3-vl:8b-instruct"  # la variante base razona aunque se le pida que no, y a veces no llega a responder
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
POSE_FPS, WIN = 10, 20  # ventana de 2 s a 10 fps; web/analysis.js usa los mismos valores


def ask_vlm(images, prompt, num_predict=10):
    import ollama
    jpgs = []
    for im in images:
        b = io.BytesIO()
        im.convert("RGB").save(b, "JPEG", quality=85)
        jpgs.append(b.getvalue())
    r = ollama.chat(model=VLM, messages=[{"role": "user", "content": prompt, "images": jpgs}],
                    options={"temperature": 0, "num_ctx": 16384, "num_predict": num_predict})  # por defecto reserva 128k y ocupa 25 GB
    return r["message"]["content"]


def parse_choice(answer, options):
    """Opción que nombra la respuesta del VLM; la más larga gana ('power clean' antes que 'clean')."""
    a = answer.lower()
    hits = [o for o in options if re.search(rf"(?<![\w-]){re.escape(o)}(?![\w-])", a)]
    return max(hits, key=len) if hits else None


def pose_features(kp, equip):
    """kp: (WIN, 33, 2) en píxeles, NaN en frames sin pose. equip: presencia 0/1 de cada EQUIPMENT."""
    kp = np.asarray(kp, float)
    hip = (kp[:, 23] + kp[:, 24]) / 2
    sh = (kp[:, 11] + kp[:, 12]) / 2
    center = np.nanmean(hip, axis=0)
    scale = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    z = ((kp - center) / scale).reshape(len(kp), -1)
    f = np.concatenate([np.nanmean(z, 0), np.nanstd(z, 0), np.nanmin(z, 0), np.nanmax(z, 0), equip])
    return np.nan_to_num(f).astype(np.float32)


def mlp_json(scaler, clf):
    """StandardScaler + MLPClassifier como JSON; web/analysis.js (mlp) hace el forward."""
    assert len(clf.classes_) > 2, "web/analysis.js asume salida softmax, hacen falta 3 clases o más"
    return {"classes": clf.classes_.tolist(), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "layers": [{"W": W.tolist(), "b": b.tolist()} for W, b in zip(clf.coefs_, clf.intercepts_)]}
