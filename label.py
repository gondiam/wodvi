"""Etiqueta sin intervención humana los vídeos de data/videos.tsv (movimiento<TAB>url) y los grabados por el
usuario en data/box/<movimiento>/ (data/box/prueba/ no se toca: es la prueba final).

Material: SAM 3 propone cajas por texto cada 6 s (un frame de cada tres ventanas) y el VLM juez descarta las malas.
Movimiento: cada vídeo trae el movimiento por el que se buscó. El VLM confirma una vez por vídeo, con los frames
de más movimiento, que de verdad lo muestra; las ventanas de 2 s en que el atleta está quieto pasan a "other".
(Etiquetar cada ventana con el VLM se probó y no es fiable con un modelo de 8B.)

    uv run python label.py      # todo, se puede cortar y reanudar
    uv run python label.py 7    # prueba: 7 frames (42 s) del primer vídeo, previews en out/preview/, no guarda nada
"""
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import supervision as sv
import torch
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw

from wod import EQUIPMENT, MERGE, MOVEMENTS, POSE_FPS, POSE_URL, WIN, ask_vlm, parse_choice

D = Path("data")
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
VERIFY = ("These frames are the moments with most movement in a video, in order. "
          "Does the video show an athlete doing {}? Answer only yes or no.")
GRID = ("This image is a grid of {} numbered crops. Which crops show a {} as their main object? "
        "Answer only with the numbers separated by commas, or none.")
EVERY = 3  # ventanas de 2 s entre frames etiquetados con SAM 3 y juez
SURE = 0.9  # cajas de SAM 3 que se aceptan sin juez: en la prueba el juez aceptó 18 de 18
MIN_MOTION = 0.1  # en longitudes de torso; colocarse sobre la barra da 0,02-0,10 y un snatch 0,12-0,30


def sam3():
    from transformers import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained("facebook/sam3").to(DEVICE).eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    texts = [proc(text=c, return_tensors="pt").to(DEVICE) for c in EQUIPMENT]

    @torch.no_grad()
    def boxes(img):
        inp = proc(images=img, return_tensors="pt").to(DEVICE)
        ve = model.get_vision_features(pixel_values=inp.pixel_values)  # una vez por imagen, no por clase
        xyxy, conf, cls = [], [], []
        for c, t in enumerate(texts):
            o = model(vision_embeds=ve, **t)
            # 0,6: entre 0,5 y 0,6 el juez solo aceptaba el 29 % y casi todo eran clases fantasma
            r = proc.post_process_instance_segmentation(o, threshold=0.6,
                                                        target_sizes=inp["original_sizes"].tolist())[0]
            xyxy += r["boxes"].tolist(); conf += r["scores"].tolist(); cls += [c] * len(r["boxes"])
        if not xyxy:
            return []
        det = sv.Detections(xyxy=np.array(xyxy), confidence=np.array(conf), class_id=np.array(cls))
        # el mismo objeto con dos clases (un disco que también sale como "dumbbell"): gana la de más puntuación.
        # La barra queda fuera: de lado su caja coincide con la del disco y las dos son correctas.
        bar = det.class_id == EQUIPMENT.index("barbell")
        rest = det[~bar].with_nms(threshold=0.7, class_agnostic=True) if (~bar).any() else det[~bar]
        det = sv.Detections.merge([det[bar], rest])
        return [(int(c), b.tolist(), float(s)) for c, b, s in zip(det.class_id, det.xyxy, det.confidence)]
    return boxes


def judge(img, items, cell=160, cols=4):
    """Juez en rejilla: una llamada por clase y frame con hasta 16 recortes numerados.
    Una llamada por caja costaba ~5 s (Ollama lleva cualquier imagen a ~1.000 tokens) y la rejilla cuesta lo mismo.
    Escribir el nombre de la clase en cada celda para juntar clases se probó y no sirve: el VLM lo acepta todo."""
    kept = [(c, b) for c, b, s in items if s >= SURE]
    for c in sorted({c for c, _, s in items if s < SURE}):
        # ponytail: una sola rejilla por clase con las 16 cajas de más puntuación; el resto de un rack lleno se pierde
        chunk = [b for cc, b, s in sorted(items, key=lambda x: -x[2])
                 if cc == c and s < SURE and min(b[2] - b[0], b[3] - b[1]) >= 16][:cols * cols]
        if not chunk:
            continue
        g = Image.new("RGB", (cols * cell, -(-len(chunk) // cols) * cell), "white")
        d = ImageDraw.Draw(g)
        for i, (x0, y0, x1, y1) in enumerate(chunk):
            px, py = (x1 - x0) * 0.1, (y1 - y0) * 0.1
            cr = img.crop((x0 - px, y0 - py, x1 + px, y1 + py))
            s = (cell - 2) / max(cr.size)  # ampliar también los pequeños: diminutos en su celda, el VLM adivina
            cr = cr.resize((round(cr.width * s) or 1, round(cr.height * s) or 1))
            x, y = i % cols * cell, i // cols * cell
            g.paste(cr, (x + (cell - cr.width) // 2, y + (cell - cr.height) // 2))
            d.rectangle((x, y, x + 34, y + 26), fill="black")
            d.text((x + 4, y + 2), str(i + 1), fill="yellow", font_size=22)
            d.rectangle((x, y, x + cell - 1, y + cell - 1), outline="gray")
        yes = {int(n) for n in re.findall(r"\d+", ask_vlm([g], GRID.format(len(chunk), EQUIPMENT[c]), num_predict=80))}
        kept += [(c, b) for i, b in enumerate(chunk) if i + 1 in yes]
    return kept


def pose_landmarker():
    path = D / "pose.task"
    if not path.exists():
        urllib.request.urlretrieve(POSE_URL, path)
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.VIDEO, num_poses=1))


def motion(kp):
    """Cuánto se mueven hombros, muñecas, caderas y tobillos en la ventana, en longitudes de torso."""
    hip, sh = (kp[:, 23] + kp[:, 24]) / 2, (kp[:, 11] + kp[:, 12]) / 2
    pts = kp[:, [11, 12, 15, 16, 23, 24, 27, 28]]
    return float(np.nanmean(np.nanstd(pts, axis=0)) / np.nanmedian(np.linalg.norm(sh - hip, axis=1)))


def label_video(path, movement, boxes, limit=None):
    cap, vid = cv2.VideoCapture(str(path)), path.stem
    (D / "frames" / vid).mkdir(parents=True, exist_ok=True)
    pose = pose_landmarker()
    frames, kp, mids = [], [], []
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
        if k % WIN == WIN // 2:  # frame central de cada ventana: verificación del movimiento y, cada EVERY, material
            img = Image.fromarray(rgb)
            mids.append(img.resize((448, 448 * h // w)))
        if k % WIN == WIN // 2 and k // WIN % EVERY == 0:
            f = D / "frames" / vid / f"{k:06d}.jpg"
            img.save(f, quality=90)
            frames.append({"file": str(f), "k": k, "boxes": [[c, *b] for c, b in judge(img, boxes(img))]})
            if limit and len(frames) >= limit:
                break
        k += 1

    n = len(kp) // WIN
    if n == 0:
        return
    wins = np.asarray(kp[:n * WIN], float).reshape(n, WIN, 33, 2)
    has_pose = (~np.isnan(wins[:, :, 23, 0])).mean(1) >= 0.5  # misma regla que train.py y poseFeatures
    mov = np.array([motion(x) if p else 0.0 for x, p in zip(wins, has_pose)])
    top = sorted(np.argsort(-mov)[:8])
    ask = MERGE.get(movement) or movement  # un power clean es un clean: no pedirle al VLM la variante exacta
    shows = parse_choice(ask_vlm([mids[i] for i in top], VERIFY.format(ask)), ["yes", "no"]) == "yes"
    # si el VLM no ve el movimiento, el vídeo no aporta etiquetas (ni siquiera "other": sería otro ejercicio)
    labels = ["" if not (shows and p) else movement if m >= MIN_MOTION else "other" for p, m in zip(has_pose, mov)]
    near = [min(frames, key=lambda fr: abs(fr["k"] - i * WIN - WIN // 2)) for i in range(n)]  # frame etiquetado más cercano
    equips = [[int(any(b[0] == c for b in fr["boxes"])) for c in range(len(EQUIPMENT))] for fr in near]
    print(f"  {movement}: el VLM {'lo confirma' if shows else 'no lo ve'}; "
          f"{labels.count(movement)} ventanas con movimiento, {labels.count('other')} quieto")

    if limit:  # modo prueba: enseñar, no guardar
        print("  movimiento por ventana:", [round(float(m), 3) for m in mov])
        out = Path("out/preview")
        out.mkdir(parents=True, exist_ok=True)
        for fr in frames[:5]:
            b = np.array([x[1:] for x in fr["boxes"]], float).reshape(-1, 4)
            det = sv.Detections(xyxy=b, class_id=np.array([x[0] for x in fr["boxes"]], int))
            im = sv.BoxAnnotator().annotate(cv2.imread(fr["file"]), det)
            im = sv.LabelAnnotator().annotate(im, det, labels=[EQUIPMENT[c] for c in det.class_id])
            cv2.imwrite(str(out / Path(fr["file"]).name), im)
        return
    (D / "labels" / f"{vid}.json").write_text(json.dumps(frames))
    np.savez(D / "windows" / f"{vid}.npz", kp=wins.reshape(-1, 33, 2), labels=np.array(labels), equip=np.array(equips))


def build_coco():
    vids = sorted(p.stem for p in (D / "labels").glob("*.json"))
    if len(vids) < 3:
        sys.exit("Hacen falta al menos 3 vídeos etiquetados (train, valid y test se reparten por vídeo).")
    shutil.rmtree(D / "coco", ignore_errors=True)  # al añadir vídeos, algunos cambian de split
    for split in ("train", "valid", "test"):
        imgs, ann = [], {}
        d = D / "coco" / split
        d.mkdir(parents=True)
        for i, vid in enumerate(vids):
            # split por vídeo: frames casi iguales nunca caen a la vez en train y valid
            if {0: "valid", 1: "test"}.get(i % 10, "train") != split:
                continue
            for fr in json.loads((D / "labels" / f"{vid}.json").read_text()):
                # los frames de todos los vídeos se llaman igual (000010.jpg…) y supervision exige nombres únicos
                f = str(d / f"{vid}_{Path(fr['file']).name}")
                shutil.copyfile(fr["file"], f)
                b = np.array([x[1:] for x in fr["boxes"]], float).reshape(-1, 4)
                ann[f] = sv.Detections(xyxy=b, class_id=np.array([x[0] for x in fr["boxes"]], int))
                imgs.append(f)
        sv.DetectionDataset(classes=EQUIPMENT, images=imgs, annotations=ann).as_coco(
            images_directory_path=str(d), annotations_path=str(d / "_annotations.coco.json"))


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    for sub in ("videos", "labels", "windows"):
        (D / sub).mkdir(parents=True, exist_ok=True)
    rows = [line.rstrip("\n").split("\t") for line in open(D / "videos.tsv") if line.strip()]
    subprocess.run(["yt-dlp", "-f", "bv*[height<=720]", "-P", str(D / "videos"), "-o", "%(id)s.%(ext)s",
                    "--download-archive", str(D / "archive.txt"), "--ignore-errors", "-a", "-"],
                   input="\n".join(url for _, url in rows), text=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # los que fallen se cuentan abajo
    sources = [(m, next((D / "videos").glob(url.split("v=")[-1] + ".*"), None)) for m, url in rows]  # None: YouTube ya no lo sirve
    for path in sorted((D / "box").glob("*/*")):
        if path.parent.name != "prueba" and path.suffix.lower() in (".mp4", ".mov", ".m4v"):
            if path.parent.name not in MOVEMENTS:
                sys.exit(f"{path.parent}: la carpeta tiene que llamarse como un movimiento de wod.MOVEMENTS")
            sources.append((path.parent.name, path))
    todo = []
    for movement, path in sources:
        if path and (limit or not (D / "labels" / f"{path.stem}.json").exists()):
            cap = cv2.VideoCapture(str(path))
            todo.append((movement, path, cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)))
    print(f"{len(sources)} vídeos, {sum(p is None for _, p in sources)} no se pueden descargar, "
          f"{len(todo)} por etiquetar", flush=True)
    todo = todo[:1] if limit else todo
    boxes = sam3()
    total, done, t0 = sum(s for *_, s in todo), 0.0, time.time()
    for i, (movement, path, secs) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] etiquetando {path.name} ({movement}, {secs:.0f} s)", flush=True)
        label_video(path, movement, boxes, limit)
        done += secs
        el = time.time() - t0
        print(f"  {100 * done / total:.0f} % del vídeo total, llevo {el / 3600:.1f} h, "
              f"quedan ~{el / done * (total - done) / 3600:.1f} h", flush=True)
    if not limit:
        build_coco()
