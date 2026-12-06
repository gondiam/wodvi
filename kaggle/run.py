"""Entrena el detector de material en una T4 de Kaggle; lo lanza kaggle/train.sh con data/coco como dataset privado.
Mismos hiperparámetros que train.py. La exportación a ONNX int8 se hace después en el Mac, con train.py 0."""
import glob
import shutil
import subprocess
import sys

EPOCHS = 50  # kaggle/train.sh lo sustituye por las épocas que se le pidan

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rfdetr[train]==1.13.0"], check=True)  # la del uv.lock
from rfdetr import RFDETRNano  # noqa: E402

ann = glob.glob("/kaggle/input/**/train/_annotations.coco.json", recursive=True)
assert ann, f"No encuentro el dataset wodvi-coco en /kaggle/input: {glob.glob('/kaggle/input/**', recursive=True)[:20]}"
# /kaggle/input es de solo lectura y todo lo que quede en /kaggle/working se guarda como salida: el dataset va a /tmp
shutil.copytree(ann[0].rsplit("/train/", 1)[0], "/tmp/coco")
RFDETRNano().train(dataset_dir="/tmp/coco", epochs=EPOCHS, batch_size=4, grad_accum_steps=4, lr=1e-4,
                   output_dir="rfdetr")
