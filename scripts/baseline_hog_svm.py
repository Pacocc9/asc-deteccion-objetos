#!/usr/bin/env python3
"""Baseline clásico: detector HOG + SVM lineal con ventana deslizante.

Para cada clase se entrenan varios detectores, uno por forma de caja (alta,
cuadrada o ancha), porque una ventana HOG tiene tamaño fijo. Los positivos son
los recortes de las etiquetas de train (con volteos), los negativos son
ventanas al azar que no tocan ningún objeto, y se hace una ronda de minería de
falsos positivos. Al predecir se junta todo por clase y se aplica NMS.

Necesita: numpy, opencv-python, scikit-learn, joblib.

Uso (desde la raíz del repo):
  python scripts/baseline_hog_svm.py train   --frames RUTA/frames --seed 0
  python scripts/baseline_hog_svm.py predict --frames RUTA/frames --seed 0 --split test
  python scripts/detection_metrics.py --split test --pred predictions/hog_svm_seed0/test

--frames es la carpeta con train/, valid/ y test/ que crea process_videos.py.
"""
import argparse
import json
import re
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.svm import LinearSVC

import detection_metrics as dm

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "models"
PREDICCIONES = RAIZ / "predictions"

LADO_MAX = 640          # las imágenes se reducen a este lado mayor
LADO_VENTANA = 80       # la ventana HOG tiene un área de LADO_VENTANA^2 píxeles (ajustado en valid)
MIN_POSITIVOS = 12      # mínimo de recortes para entrenar un detector
NEG_POR_IMAGEN = 25
MAX_NEG_DUROS = 4000
C_SVM = 0.01            # regularización del SVM (ajustado en valid)
ESCALA = 1.05           # paso entre escalas de la pirámide al predecir (ajustado en valid)
PASO_VENTANA = 8        # desplazamiento de la ventana al predecir, en píxeles (ajustado en valid)
UMBRAL_NMS = 0.5        # (ajustado en valid; ver results/hog_svm_ajuste_valid.json)
GRUPOS = (("alta", 0.0, 0.7), ("cuadrada", 0.7, 1.4), ("ancha", 1.4, 99.0))


def redondea8(x, minimo=32):
    return max(minimo, int(round(x / 8)) * 8)


def hog_para(ventana):
    if not hasattr(cv2, "HOGDescriptor"):
        raise SystemExit(
            f"Tu OpenCV ({cv2.__version__}) no incluye HOGDescriptor. Instala la 4.11:\n"
            "  py -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python\n"
            "  py -m pip install opencv-python==4.11.0.86")
    return cv2.HOGDescriptor(ventana, (16, 16), (8, 8), (8, 8), 9)


def cargar_imagen(ruta):
    img = cv2.imread(str(ruta))
    if img is None:
        raise SystemExit(f"No puedo leer {ruta}")
    h, w = img.shape[:2]
    s = LADO_MAX / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def ruta_de_clave(frames, reparto, k):
    nombre = re.sub(r"-(\d+)$", r".\1", k) + ".jpg"
    return Path(frames) / reparto / nombre


def cargar_reparto(frames, reparto):
    """Lista de (clave, imagen, cajas en píxeles [cls, x1, y1, x2, y2])."""
    datos = []
    for k, g in dm.leer_gt(reparto).items():
        ruta = ruta_de_clave(frames, reparto, k)
        if not ruta.exists():
            raise SystemExit(f"Falta la imagen {ruta}")
        img = cargar_imagen(ruta)
        h, w = img.shape[:2]
        cajas = np.zeros((len(g), 5))
        if len(g):
            xy = dm._xyxy(g[:, 1:5]) * np.array([w, h, w, h])
            cajas = np.concatenate([g[:, :1], xy], axis=1)
        datos.append((k, img, cajas))
    return datos


def grupo_de(ar):
    for i, (_, a, b) in enumerate(GRUPOS):
        if a <= ar < b:
            return i
    return len(GRUPOS) - 1


def recorte(img, x1, y1, x2, y2, ventana):
    h, w = img.shape[:2]
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return cv2.resize(img[y1:y2, x1:x2], ventana, interpolation=cv2.INTER_AREA)


def descriptores(hog, ventanas):
    return np.array([hog.compute(v).ravel() for v in ventanas], dtype=np.float32)


def negativos_al_azar(datos, ventana, rng, n_por_imagen):
    ancho, alto = ventana
    ar = ancho / alto
    salida = []
    for _, img, cajas in datos:
        h, w = img.shape[:2]
        hallados, intentos = 0, 0
        while hallados < n_por_imagen and intentos < n_por_imagen * 20:
            intentos += 1
            alto_v = rng.uniform(0.12, 0.8) * min(h, w) / min(1.0, ar) if ar < 1 else rng.uniform(0.12, 0.8) * min(h, w) / ar
            ancho_v = alto_v * ar
            if ancho_v >= w or alto_v >= h:
                continue
            x1, y1 = rng.uniform(0, w - ancho_v), rng.uniform(0, h - alto_v)
            caja = np.array([[x1, y1, x1 + ancho_v, y1 + alto_v]])
            if len(cajas) and dm.iou_matriz(caja, cajas[:, 1:5]).max() >= 0.15:
                continue
            v = recorte(img, x1, y1, x1 + ancho_v, y1 + alto_v, ventana)
            if v is not None:
                salida.append(v)
                hallados += 1
    return salida


def positivos(datos, clase, grupo, ventana):
    salida = []
    for _, img, cajas in datos:
        for c, x1, y1, x2, y2 in cajas:
            if int(c) != clase:
                continue
            if grupo_de((x2 - x1) / max(y2 - y1, 1e-6)) != grupo:
                continue
            v = recorte(img, x1, y1, x2, y2, ventana)
            if v is None:
                continue
            salida += [v, v[:, ::-1], v[::-1, :], v[::-1, ::-1]]
    return salida


def configurar_detector(hog, w, b):
    hog.setSVMDetector(np.concatenate([w, [b]]).astype(np.float32))


def detectar(hog, img, umbral, escala=ESCALA, paso=PASO_VENTANA):
    rects, pesos = hog.detectMultiScale(img, hitThreshold=umbral, winStride=(paso, paso),
                                        padding=(0, 0), scale=escala, groupThreshold=0)
    if len(rects) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    r = np.asarray(rects, dtype=float)
    return np.stack([r[:, 0], r[:, 1], r[:, 0] + r[:, 2], r[:, 1] + r[:, 3]], axis=1), \
        np.asarray(pesos, dtype=float).ravel()


def nms(cajas, pesos, umbral=0.4, maximo=50):
    orden = list(np.argsort(-pesos))
    elegidas = []
    while orden and len(elegidas) < maximo:
        i = orden.pop(0)
        elegidas.append(i)
        if orden:
            iou = dm.iou_matriz(cajas[i:i + 1], cajas[orden])[0]
            orden = [j for j, v in zip(orden, iou) if v < umbral]
    return elegidas


def cmd_train(args):
    cv2.setNumThreads(args.hilos)
    rng = np.random.default_rng(args.seed)
    nombres = dm.leer_nombres_clases()
    datos = cargar_reparto(args.frames, "train")
    print(f"Imágenes de train: {len(datos)}")
    detectores = []
    for clase, nombre in enumerate(nombres):
        for g, (gnombre, _, _) in enumerate(GRUPOS):
            ars = [(x2 - x1) / max(y2 - y1, 1e-6)
                   for _, _, cajas in datos for c, x1, y1, x2, y2 in cajas
                   if int(c) == clase and grupo_de((x2 - x1) / max(y2 - y1, 1e-6)) == g]
            if len(ars) < MIN_POSITIVOS:
                print(f"{nombre}/{gnombre}: solo {len(ars)} ejemplos, se omite")
                continue
            ar = float(np.median(ars))
            area = args.lado ** 2
            ventana = (redondea8(np.sqrt(area * ar)), redondea8(np.sqrt(area / ar)))
            hog = hog_para(ventana)
            pos = positivos(datos, clase, g, ventana)
            neg = negativos_al_azar(datos, ventana, rng, NEG_POR_IMAGEN)
            X = np.concatenate([descriptores(hog, pos), descriptores(hog, neg)])
            y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
            svm = LinearSVC(C=args.C, max_iter=5000, random_state=args.seed).fit(X, y)
            # una ronda de falsos positivos "duros"
            configurar_detector(hog, svm.coef_[0], svm.intercept_[0])
            duros = []
            for _, img, cajas in datos:
                rects, pesos = detectar(hog, img, 0.0, 1.2)
                propios = cajas[cajas[:, 0] == clase][:, 1:5] if len(cajas) else np.zeros((0, 4))
                for r, p in zip(rects, pesos):
                    if len(propios) and dm.iou_matriz(r[None], propios).max() >= 0.3:
                        continue
                    v = recorte(img, *r, ventana)
                    if v is not None:
                        duros.append((p, v))
            duros.sort(key=lambda t: -t[0])
            duros = [v for _, v in duros[:MAX_NEG_DUROS]]
            if duros:
                X = np.concatenate([X, descriptores(hog, duros)])
                y = np.concatenate([y, np.zeros(len(duros))])
                svm = LinearSVC(C=args.C, max_iter=5000, random_state=args.seed).fit(X, y)
            print(f"{nombre}/{gnombre}: ventana {ventana}, {len(pos)} positivos, "
                  f"{len(neg)} negativos, {len(duros)} negativos duros")
            detectores.append({"clase": clase, "grupo": gnombre, "ventana": ventana,
                               "w": svm.coef_[0].astype(np.float32),
                               "b": float(svm.intercept_[0])})
    MODELOS.mkdir(exist_ok=True)
    destino = MODELOS / f"hog_svm{args.tag}_seed{args.seed}.joblib"
    joblib.dump({"detectores": detectores, "nombres": nombres, "seed": args.seed,
                 "lado_max": LADO_MAX, "C": args.C, "lado_ventana": args.lado}, destino)
    print("Modelo guardado en", destino)


def predecir_imagen(modelo, hogs, img, umbral, escala=ESCALA, paso=PASO_VENTANA, umbral_nms=UMBRAL_NMS):
    h, w = img.shape[:2]
    por_clase = {}
    for det, hog in zip(modelo["detectores"], hogs):
        cajas, pesos = detectar(hog, img, umbral, escala, paso)
        if len(cajas):
            por_clase.setdefault(det["clase"], []).append((cajas, pesos))
    salida = []
    for clase, trozos in por_clase.items():
        cajas = np.concatenate([t[0] for t in trozos])
        pesos = np.concatenate([t[1] for t in trozos])
        for i in nms(cajas, pesos, umbral_nms):
            x1, y1, x2, y2 = cajas[i]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            salida.append((clase, float(1 / (1 + np.exp(-pesos[i]))),
                           (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return salida


def cmd_predict(args):
    cv2.setNumThreads(args.hilos)
    modelo = joblib.load(MODELOS / f"hog_svm{args.tag}_seed{args.seed}.joblib")
    hogs = []
    for det in modelo["detectores"]:
        hog = hog_para(tuple(det["ventana"]))
        configurar_detector(hog, det["w"], det["b"])
        hogs.append(hog)
    datos = cargar_reparto(args.frames, args.split)
    salida = PREDICCIONES / f"hog_svm{args.tag}_seed{args.seed}" / args.split
    salida.mkdir(parents=True, exist_ok=True)
    tiempos = []
    for k, img, _ in datos:
        t0 = time.perf_counter()
        filas = predecir_imagen(modelo, hogs, img, args.umbral, args.escala, args.paso_ventana, args.nms)
        tiempos.append(time.perf_counter() - t0)
        (salida / f"{k}.txt").write_text(
            "".join(f"{c} {conf:.5f} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, conf, x, y, w, h in filas))
    # el primer fotograma se descarta del cálculo por ser de calentamiento
    t = np.array(tiempos[1:] if len(tiempos) > 1 else tiempos)
    resumen = {"imagenes": len(datos), "ms_por_imagen": float(t.mean() * 1000),
               "fps": float(1 / t.mean()), "hilos": args.hilos, "lado_max": LADO_MAX,
               "escala": args.escala, "paso_ventana": args.paso_ventana, "nms": args.nms,
               "nota": "Solo CPU. Incluye leer la imagen ya cargada, HOG, SVM y NMS."}
    resultados = RAIZ / "results"
    resultados.mkdir(exist_ok=True)
    (resultados / f"hog_svm{args.tag}_seed{args.seed}_{args.split}_velocidad.json").write_text(
        json.dumps(resumen, indent=2))
    print(f"{len(datos)} imágenes -> {salida}")
    print(f"Velocidad: {resumen['ms_por_imagen']:.0f} ms/imagen = {resumen['fps']:.2f} FPS (CPU, {args.hilos} hilos)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--frames", required=True, help="carpeta con train/, valid/ y test/")
    comun.add_argument("--seed", type=int, default=0)
    comun.add_argument("--hilos", type=int, default=1, help="hilos de OpenCV (1 = medida justa de FPS)")
    comun.add_argument("--tag", default="", help="sufijo del nombre del modelo (para probar ajustes)")
    p = sub.add_parser("train", parents=[comun])
    p.add_argument("--C", type=float, default=C_SVM)
    p.add_argument("--lado", type=int, default=LADO_VENTANA, help="lado de la ventana HOG cuadrada equivalente")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("predict", parents=[comun])
    p.add_argument("--split", default="test", choices=["train", "valid", "test"])
    p.add_argument("--umbral", type=float, default=-0.5, help="umbral mínimo del SVM")
    p.add_argument("--escala", type=float, default=ESCALA)
    p.add_argument("--paso-ventana", type=int, default=PASO_VENTANA)
    p.add_argument("--nms", type=float, default=UMBRAL_NMS)
    p.set_defaults(func=cmd_predict)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
