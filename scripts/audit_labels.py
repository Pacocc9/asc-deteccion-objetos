#!/usr/bin/env python3
"""Auditoría de etiquetas con ayuda de un modelo entrenado.

Pasa un YOLO por todas las imágenes (train, valid y test) y marca como
sospechosas las que tienen:
  - falta:   una detección muy segura que no coincide con ninguna etiqueta
             (posible caja olvidada, por ejemplo un objeto cortado por el borde)
  - sobra:   una etiqueta que el modelo no encuentra ni con confianza baja
             (posible caja de más, o un objeto parecido etiquetado por error)
  - clase:   una detección muy segura encima de una etiqueta de otra clase

Que una imagen salga marcada NO significa que esté mal: hay que mirarla. Para
eso se dibuja cada imagen marcada en audit/ (verde = etiqueta, rojo = lo que
el modelo cree que falta o que no encuentra) y se escribe data/label_audit.csv.

Necesita: ultralytics, opencv-python, numpy.

Uso:
  python scripts/audit_labels.py --pesos runs/yolo11n_seed0/weights/best.pt --frames RUTA/frames
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

import detection_metrics as dm

RAIZ = Path(__file__).resolve().parent.parent
CONF_ALTA = 0.5     # una detección por encima de esto "debería" tener etiqueta
CONF_BAJA = 0.1     # una etiqueta sin ninguna detección por encima de esto es sospechosa
IOU_COINCIDE = 0.3


def ruta_de_clave(frames, reparto, k):
    return Path(frames) / reparto / (re.sub(r"-(\d+)$", r".\1", k) + ".jpg")


def sospechas(gt, pred):
    """gt (n,5) cls,xc,yc,w,h; pred (m,6) cls,conf,xc,yc,w,h -> lista de (tipo, cls, conf, caja)."""
    salida = []
    gx = dm._xyxy(gt[:, 1:5]) if len(gt) else np.zeros((0, 4))
    px = dm._xyxy(pred[:, 2:6]) if len(pred) else np.zeros((0, 4))
    iou = dm.iou_matriz(px, gx) if len(px) and len(gx) else np.zeros((len(px), len(gx)))
    for i, p in enumerate(pred):
        if p[1] < CONF_ALTA:
            continue
        misma = [j for j in range(len(gt)) if gt[j, 0] == p[0]]
        otra = [j for j in range(len(gt)) if gt[j, 0] != p[0]]
        if misma and iou[i, misma].max() >= IOU_COINCIDE:
            continue
        if otra and iou[i, otra].max() >= 0.5:
            salida.append(("clase", int(p[0]), float(p[1]), p[2:6]))
        else:
            salida.append(("falta", int(p[0]), float(p[1]), p[2:6]))
    for j, g in enumerate(gt):
        cand = [i for i in range(len(pred)) if pred[i, 0] == g[0] and pred[i, 1] >= CONF_BAJA]
        if not cand or iou[cand, j].max() < IOU_COINCIDE:
            salida.append(("sobra", int(g[0]), float("nan"), g[1:5]))
    return salida


def dibujar(ruta, gt, marcas, nombres, destino):
    img = cv2.imread(str(ruta))
    h, w = img.shape[:2]
    escala = 900 / max(h, w)
    img = cv2.resize(img, (round(w * escala), round(h * escala)))
    h, w = img.shape[:2]

    def rect(caja, color, texto, grosor):
        x1, y1, x2, y2 = (dm._xyxy(np.array([caja]))[0] * [w, h, w, h]).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, grosor)
        cv2.putText(img, texto, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    for g in gt:
        rect(g[1:5], (0, 200, 0), nombres[int(g[0])], 2)
    for tipo, c, conf, caja in marcas:
        texto = {"falta": f"FALTA? {nombres[c]} {conf:.2f}",
                 "clase": f"CLASE? {nombres[c]} {conf:.2f}",
                 "sobra": f"SOBRA? {nombres[c]}"}[tipo]
        rect(caja, (0, 0, 255), texto, 3)
    cv2.imwrite(str(destino), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--frames", required=True, help="carpeta con train/, valid/ y test/")
    args = ap.parse_args()
    from ultralytics import YOLO

    modelo = YOLO(args.pesos)
    nombres = dm.leer_nombres_clases()
    carpeta = RAIZ / "audit"
    carpeta.mkdir(exist_ok=True)
    filas, por_tipo, imagenes = [], {"falta": 0, "sobra": 0, "clase": 0}, 0
    for reparto in ("train", "valid", "test"):
        gt = dm.leer_gt(reparto)
        for k, g in gt.items():
            ruta = ruta_de_clave(args.frames, reparto, k)
            if not ruta.exists():
                raise SystemExit(f"Falta la imagen {ruta}")
            r = modelo.predict(str(ruta), imgsz=640, conf=CONF_BAJA, iou=0.6, device="cpu",
                               verbose=False)[0]
            b = r.boxes
            pred = np.array([[c, p, *xywh] for c, p, xywh in
                             zip(b.cls.tolist(), b.conf.tolist(), b.xywhn.tolist())]).reshape(-1, 6)
            marcas = sospechas(g, pred)
            if not marcas:
                continue
            imagenes += 1
            for tipo, c, conf, caja in marcas:
                por_tipo[tipo] += 1
                filas.append({"reparto": reparto, "imagen": ruta.name, "tipo": tipo,
                              "clase": nombres[c], "confianza": "" if np.isnan(conf) else f"{conf:.2f}"})
            dibujar(ruta, g, marcas, nombres, carpeta / f"{reparto}_{ruta.stem}.jpg")
        print(f"{reparto}: revisado")
    with open(RAIZ / "data" / "label_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["reparto", "imagen", "tipo", "clase", "confianza"])
        w.writeheader()
        w.writerows(filas)
    print(f"\nImágenes marcadas: {imagenes} | posibles cajas que faltan: {por_tipo['falta']}, "
          f"que sobran: {por_tipo['sobra']}, de clase dudosa: {por_tipo['clase']}")
    print("Detalle en data/label_audit.csv; imágenes para revisar en", carpeta)


if __name__ == "__main__":
    main()
