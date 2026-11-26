#!/usr/bin/env python3
"""Métricas de detección comunes a todos los modelos (HOG+SVM y YOLO).

Calcula AP por clase y mAP a un umbral de IoU (por defecto 0,75) a partir de:
  - etiquetas reales: dataset/labels/<reparto>/*.txt  (formato YOLO)
  - predicciones:     una carpeta con un .txt por imagen, líneas
                      "clase confianza xc yc w h" (coordenadas normalizadas)

El AP usa interpolación de 101 puntos, como COCO y Ultralytics. Las predicciones
se emparejan con las etiquetas imagen a imagen (por confianza descendente), así
que cada detección es verdadera o falsa de forma independiente del resto de
imágenes: eso permite remuestrear imágenes o clips para el intervalo bootstrap.

Solo usa numpy.

Uso:
  python scripts/detection_metrics.py --split test --pred predictions/hog_svm_seed0/test
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
DATASET = RAIZ / "dataset"


def clave(nombre):
    """'s1_clip01_t000-80_jpg.rf.<hash>.txt' -> 's1_clip01_t000-80'."""
    return re.split(r"_jpg\.rf\.", nombre)[0]


def clave_de_fotograma(nombre):
    """'s1_clip01_t000.80.jpg' -> 's1_clip01_t000-80'."""
    return Path(nombre).stem.replace(".", "-")


def clip_de_clave(k):
    return re.sub(r"_t\d+-\d+$", "", k)


def leer_nombres_clases(dataset=DATASET):
    texto = (Path(dataset) / "data.yaml").read_text(encoding="utf-8")
    m = re.search(r"names:\s*\[(.*?)\]", texto, re.S)
    return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]


def leer_gt(reparto, dataset=DATASET):
    """clave -> array (n, 5) con clase, xc, yc, w, h."""
    gt = {}
    for p in sorted((Path(dataset) / "labels" / reparto).glob("*.txt")):
        filas = [list(map(float, l.split()[:5])) for l in p.read_text().splitlines()
                 if len(l.split()) >= 5]
        gt[clave(p.name)] = np.array(filas, dtype=float).reshape(-1, 5)
    return gt


def leer_pred(carpeta):
    """clave -> array (n, 6) con clase, conf, xc, yc, w, h."""
    pred = {}
    for p in Path(carpeta).glob("*.txt"):
        filas = [list(map(float, l.split()[:6])) for l in p.read_text().splitlines()
                 if len(l.split()) >= 6]
        pred[clave_de_fotograma(p.name) if p.name.endswith(".jpg.txt") else p.stem] = \
            np.array(filas, dtype=float).reshape(-1, 6)
    return pred


def _xyxy(a):
    return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2,
                     a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], axis=1)


def iou_matriz(a, b):
    """a (n,4) y b (m,4) en xyxy -> (n,m)."""
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def emparejar_imagen(gt, pred, clase, umbral):
    """Detecciones de una clase en una imagen -> (conf, es_verdadera) y nº de GT."""
    g = gt[gt[:, 0] == clase] if len(gt) else np.zeros((0, 5))
    d = pred[pred[:, 0] == clase] if len(pred) else np.zeros((0, 6))
    if len(d) == 0:
        return np.zeros(0), np.zeros(0, dtype=bool), len(g)
    d = d[np.argsort(-d[:, 1], kind="stable")]
    tp = np.zeros(len(d), dtype=bool)
    if len(g):
        iou = iou_matriz(_xyxy(d[:, 2:6]), _xyxy(g[:, 1:5]))
        usados = np.zeros(len(g), dtype=bool)
        for i in range(len(d)):
            cand = np.where(~usados)[0]
            if len(cand) == 0:
                break
            j = cand[np.argmax(iou[i, cand])]
            if iou[i, j] >= umbral:
                tp[i] = True
                usados[j] = True
    return d[:, 1], tp, len(g)


def ap_desde(conf, tp, n_gt):
    """AP con interpolación de 101 puntos."""
    if n_gt == 0:
        return float("nan")
    if len(conf) == 0:
        return 0.0
    orden = np.argsort(-conf, kind="stable")
    tp = tp[orden].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(rec, r, side="left")
        ap += prec[idx] if idx < len(prec) else 0.0
    return ap / 101


def tabla_de_emparejamientos(gt, pred, n_clases, umbral):
    """clave -> lista por clase de (conf, tp, n_gt). Se calcula una vez; sirve para el bootstrap."""
    tabla = {}
    for k, g in gt.items():
        p = pred.get(k, np.zeros((0, 6)))
        tabla[k] = [emparejar_imagen(g, p, c, umbral) for c in range(n_clases)]
    return tabla


def map_de_tabla(tabla, claves, n_clases):
    """AP por clase y mAP sobre las imágenes de 'claves' (puede haber repetidas)."""
    aps = []
    for c in range(n_clases):
        conf = [tabla[k][c][0] for k in claves]
        tp = [tabla[k][c][1] for k in claves]
        n_gt = sum(tabla[k][c][2] for k in claves)
        aps.append(ap_desde(np.concatenate(conf) if conf else np.zeros(0),
                            np.concatenate(tp) if tp else np.zeros(0, dtype=bool), n_gt))
    validos = [a for a in aps if not np.isnan(a)]
    return aps, (float(np.mean(validos)) if validos else float("nan"))


def evaluar(reparto, carpeta_pred, umbral=0.75, dataset=DATASET):
    nombres = leer_nombres_clases(dataset)
    gt = leer_gt(reparto, dataset)
    pred = leer_pred(carpeta_pred)
    faltan = [k for k in gt if k not in pred]
    tabla = tabla_de_emparejamientos(gt, pred, len(nombres), umbral)
    aps, m = map_de_tabla(tabla, list(gt), len(nombres))
    return nombres, aps, m, len(gt), len(faltan)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["train", "valid", "test"])
    ap.add_argument("--pred", required=True, help="carpeta con las predicciones .txt")
    ap.add_argument("--iou", type=float, nargs="+", default=[0.75, 0.5])
    ap.add_argument("--json", help="guardar el resultado en este archivo")
    args = ap.parse_args()
    salida = {}
    for u in args.iou:
        nombres, aps, m, n, faltan = evaluar(args.split, args.pred, u)
        print(f"mAP@{u:.2f} = {m:.4f}   ({n} imágenes; sin archivo de predicción: {faltan})")
        for nom, a in zip(nombres, aps):
            print(f"   {nom:15s} AP = {a:.4f}")
        salida[f"{u:.2f}"] = {"mAP": m, "AP": dict(zip(nombres, aps))}
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
