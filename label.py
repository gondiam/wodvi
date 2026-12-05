"""Etiqueta los vídeos de data/urls.txt sin intervención humana.

Material: SAM 3 propone cajas por texto a 1 fps y el VLM juez descarta las malas.
Movimiento: pose a 10 fps y el VLM nombra el ejercicio de cada ventana de 2 s.

    uv run python label.py      # todo, se puede cortar y reanudar
    uv run python label.py 20   # prueba: 20 frames del primer vídeo, previews en out/preview/, no guarda nada
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import supervision as sv
import torch
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

from wod import EQUIPMENT, MOVEMENTS, POSE_FPS, POSE_URL, WIN, ask_vlm, parse_choice

D = Path("data")
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
MOVE_PROMPT = (
    "These 6 frames are in order and come from a 2-second CrossFit or Hyrox video. "
    "Which movement is the main athlete doing? Answer with exactly one option from this list: "
    + ", ".join(MOVEMENTS) + ". If none fits, or the athlete is resting or changing station, answer other."
)


def sam3():
    from transformers import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained("facebook/sam3").to(DEVICE).eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    texts = [proc(text=c, return_tensors="pt").to(DEVICE) for c in EQUIPMENT]

    @torch.no_grad()
    def boxes(img):
        inp = proc(images=img, return_tensors="pt").to(DEVICE)
        ve = model.get_vision_features(pixel_values=inp.pixel_values)  # una vez por imagen, no por clase
        out = []
        for c, t in enumerate(texts):
            o = model(vision_embeds=ve, **t)
            r = proc.post_process_instance_segmentation(o, threshold=0.5,
                                                        target_sizes=inp["original_sizes"].tolist())[0]
            out += [(c, b.tolist()) for b in r["boxes"]]
        return out
    return boxes


def judge(img, c, box):
    x0, y0, x1, y1 = box
    if min(x1 - x0, y1 - y0) < 16:
        return False
    px, py = (x1 - x0) * 0.1, (y1 - y0) * 0.1
    crop = img.crop((x0 - px, y0 - py, x1 + px, y1 + py))
    ans = ask_vlm([crop], f"Is the main object in this image a {EQUIPMENT[c]}? Answer only yes or no.")
    return parse_choice(ans, ["yes", "no"]) == "yes"


def pose_landmarker():
    path = D / "pose.task"
    if not path.exists():
        urllib.request.urlretrieve(POSE_URL, path)
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.VIDEO, num_poses=1))


def label_video(path, boxes, limit=None):
    cap, vid = cv2.VideoCapture(str(path)), path.stem
    (D / "frames" / vid).mkdir(parents=True, exist_ok=True)
    pose = pose_landmarker()
    frames, kp, win, labels, equips = [], [], [], [], []
    k, next_t = 0, 0.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t + 1e-6 < next_t:
            continue
        next_t += 1 / POSE_FPS
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        res = pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), k * 1000 // POSE_FPS)
        kp.append([[p.x * w, p.y * h] for p in res.pose_landmarks[0]] if res.pose_landmarks
                  else np.full((33, 2), np.nan))
        img = Image.fromarray(rgb)
        win.append(img.resize((512, 512 * h // w)))
        if k % POSE_FPS == 0:  # 1 fps: SAM 3 + juez
            f = D / "frames" / vid / f"{k:06d}.jpg"
            img.save(f, quality=90)
            frames.append({"file": str(f), "k": k, "boxes": [[c, *b] for c, b in boxes(img) if judge(img, c, b)]})
            if limit and len(frames) >= limit:
                break
        k += 1
        if len(win) == WIN:  # ventana completa: material visto en ella + movimiento según el VLM
            k0 = k - WIN
            seen = {b[0] for fr in frames if fr["k"] >= k0 for b in fr["boxes"]}
            equips.append([int(i in seen) for i in range(len(EQUIPMENT))])
            has_pose = ~np.isnan(np.asarray(kp[k0:], float)[:, 23, 0])
            picks = [win[i] for i in np.linspace(0, WIN - 1, 6).astype(int)]
            # ponytail: sin pose en la mitad de la ventana no se pregunta; train.py la descarta igual
            labels.append(parse_choice(ask_vlm(picks, MOVE_PROMPT), MOVEMENTS) or "other"
                          if has_pose.mean() >= 0.5 else "")
            win = []

    if limit:  # modo prueba: enseñar, no guardar
        out = Path("out/preview")
        out.mkdir(parents=True, exist_ok=True)
        for fr in frames[:5]:
            b = np.array([x[1:] for x in fr["boxes"]], float).reshape(-1, 4)
            det = sv.Detections(xyxy=b, class_id=np.array([x[0] for x in fr["boxes"]], int))
            im = cv2.imread(fr["file"])
            im = sv.BoxAnnotator().annotate(im, det)
            im = sv.LabelAnnotator().annotate(im, det, labels=[EQUIPMENT[c] for c in det.class_id])
            cv2.imwrite(str(out / Path(fr["file"]).name), im)
        print("movimientos por ventana:", labels)
        return
    (D / "labels" / f"{vid}.json").write_text(json.dumps(frames))
    np.savez(D / "windows" / f"{vid}.npz", kp=np.asarray(kp[:len(labels) * WIN], float),
             labels=np.array(labels), equip=np.array(equips).reshape(-1, len(EQUIPMENT)))


def build_coco():
    vids = sorted(p.stem for p in (D / "labels").glob("*.json"))
    if len(vids) < 3:
        sys.exit("Hacen falta al menos 3 vídeos etiquetados (train, valid y test se reparten por vídeo).")
    for split in ("train", "valid", "test"):
        imgs, ann = [], {}
        for i, vid in enumerate(vids):
            # split por vídeo: frames casi iguales nunca caen a la vez en train y valid
            if {0: "valid", 1: "test"}.get(i % 10, "train") != split:
                continue
            for fr in json.loads((D / "labels" / f"{vid}.json").read_text()):
                b = np.array([x[1:] for x in fr["boxes"]], float).reshape(-1, 4)
                ann[fr["file"]] = sv.Detections(xyxy=b, class_id=np.array([x[0] for x in fr["boxes"]], int))
                imgs.append(fr["file"])
        d = D / "coco" / split
        sv.DetectionDataset(classes=EQUIPMENT, images=imgs, annotations=ann).as_coco(
            images_directory_path=str(d), annotations_path=str(d / "_annotations.coco.json"))


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    for sub in ("videos", "labels", "windows"):
        (D / sub).mkdir(parents=True, exist_ok=True)
    subprocess.run(["yt-dlp", "-f", "bv*[height<=720]", "-P", str(D / "videos"), "-o", "%(id)s.%(ext)s",
                    "--download-archive", str(D / "archive.txt"), "-a", str(D / "urls.txt")], check=True)
    boxes = sam3()
    for path in sorted((D / "videos").iterdir()):
        if limit or not (D / "labels" / f"{path.stem}.json").exists():
            print("etiquetando", path.name)
            label_video(path, boxes, limit)
            if limit:
                break
    if not limit:
        build_coco()
