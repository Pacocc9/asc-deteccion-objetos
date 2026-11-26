#!/usr/bin/env python3
"""Mide la velocidad (FPS) de un modelo YOLO en CPU, en las mismas condiciones
que el baseline HOG+SVM: imágenes de test ya cargadas y reducidas a 640 px de
lado mayor, y por defecto 1 solo hilo. El tiempo incluye preprocesado,
inferencia y NMS (todo lo que hace model.predict).

Necesita: ultralytics (y con ella torch), opencv-python, numpy.

Uso:
  python scripts/speed_yolo.py --pesos RUTA/best.pt --nombre yolo11n_seed0 --frames RUTA/frames
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
LADO_MAX = 640


def cargar(ruta):
    img = cv2.imread(str(ruta))
    h, w = img.shape[:2]
    s = LADO_MAX / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", required=True, help="archivo best.pt")
    ap.add_argument("--nombre", required=True, help="por ejemplo yolo11n_seed0")
    ap.add_argument("--frames", required=True, help="carpeta con train/, valid/ y test/")
    ap.add_argument("--hilos", type=int, default=1)
    ap.add_argument("--calentamiento", type=int, default=5)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.hilos)
    cv2.setNumThreads(args.hilos)
    from ultralytics import YOLO

    rutas = sorted((Path(args.frames) / "test").glob("*.jpg"))
    if not rutas:
        raise SystemExit(f"No hay imágenes en {Path(args.frames) / 'test'}")
    imagenes = [cargar(r) for r in rutas]
    modelo = YOLO(args.pesos)
    opciones = dict(imgsz=640, conf=0.25, iou=0.6, device="cpu", verbose=False)
    for img in imagenes[:args.calentamiento]:
        modelo.predict(img, **opciones)
    tiempos = []
    for img in imagenes:
        t0 = time.perf_counter()
        modelo.predict(img, **opciones)
        tiempos.append(time.perf_counter() - t0)
    t = np.array(tiempos)
    resumen = {"modelo": args.nombre, "imagenes": len(t), "ms_por_imagen": float(t.mean() * 1000),
               "fps": float(1 / t.mean()), "hilos": args.hilos, "lado_max": LADO_MAX,
               "dispositivo": "cpu", "torch": torch.__version__,
               "nota": "Imágenes precargadas; incluye preprocesado, inferencia y NMS."}
    destino = RAIZ / "results" / f"{args.nombre}_test_velocidad.json"
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(json.dumps(resumen, indent=2))
    print(f"{args.nombre}: {resumen['ms_por_imagen']:.0f} ms/imagen = {resumen['fps']:.2f} FPS "
          f"(CPU, {args.hilos} hilo(s))")


if __name__ == "__main__":
    main()
