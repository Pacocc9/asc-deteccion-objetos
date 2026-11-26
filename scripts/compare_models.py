#!/usr/bin/env python3
"""Tablas finales de comparación en test para el informe:

  1. mAP@0,75 y mAP@0,50 por modelo (media y desviación de las 3 semillas) y FPS.
  2. mAP@0,75 por sesión (luz/fondo) y por clase.
  3. Intervalo de confianza bootstrap pareado (95 %) de la diferencia de mAP@0,75
     entre modelos. Se remuestrean CLIPS de test con reemplazo (los fotogramas de
     un mismo vídeo están correlacionados, así que el clip es la unidad honesta),
     y en cada remuestreo se evalúan todos los modelos sobre las mismas imágenes
     (por eso es "pareado"). Cada modelo se resume como la media de sus semillas.

Lee las predicciones de predictions/<modelo>_seed<s>/test y las velocidades de
results/<modelo>_seed<s>_test_velocidad.json (si existen). Escribe
results/comparacion_test.json.

Uso:
  python scripts/compare_models.py
  python scripts/compare_models.py --modelos hog_svm yolo11n yolo11l --B 5000
"""
import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

import detection_metrics as dm

RAIZ = Path(__file__).resolve().parent.parent


def sesion_de_clave(k):
    return k.split("_clip")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", nargs="+", default=["hog_svm", "yolo11n", "yolo11l"])
    ap.add_argument("--semillas", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--B", type=int, default=5000, help="número de remuestreos bootstrap")
    ap.add_argument("--unidad", choices=["clip", "imagen"], default="clip")
    ap.add_argument("--seed", type=int, default=0, help="semilla del bootstrap")
    args = ap.parse_args()

    nombres = dm.leer_nombres_clases()
    nc = len(nombres)
    gt = dm.leer_gt("test")
    claves = sorted(gt)
    tablas = {}  # (modelo, semilla, umbral) -> tabla
    for m in args.modelos:
        for s in args.semillas:
            carpeta = RAIZ / "predictions" / f"{m}_seed{s}" / "test"
            if not carpeta.exists():
                raise SystemExit(f"Faltan las predicciones de {m} semilla {s}: {carpeta}")
            pred = dm.leer_pred(carpeta)
            faltan = sum(1 for k in claves if k not in pred)
            if faltan:
                print(f"AVISO: {m} semilla {s} no tiene predicción para {faltan} imágenes")
            for u in (0.75, 0.5):
                tablas[(m, s, u)] = dm.tabla_de_emparejamientos(gt, pred, nc, u)

    salida = {"modelos": args.modelos, "semillas": args.semillas, "clases": nombres}

    # 1. Resumen global
    print("\n1) Resumen en test (media ± desviación de las semillas)")
    print(f"{'modelo':10s} {'mAP@0,75':>17s} {'mAP@0,50':>17s} {'FPS (CPU)':>10s}")
    resumen = {}
    for m in args.modelos:
        v75 = [dm.map_de_tabla(tablas[(m, s, 0.75)], claves, nc)[1] for s in args.semillas]
        v50 = [dm.map_de_tabla(tablas[(m, s, 0.5)], claves, nc)[1] for s in args.semillas]
        fps = []
        for s in args.semillas:
            f = RAIZ / "results" / f"{m}_seed{s}_test_velocidad.json"
            if f.exists():
                fps.append(json.loads(f.read_text())["fps"])
        resumen[m] = {"mAP75": v75, "mAP50": v50, "fps": fps}
        fps_txt = f"{np.mean(fps):10.2f}" if fps else f"{'n/d':>10s}"
        print(f"{m:10s} {np.mean(v75):8.4f} ± {np.std(v75, ddof=1):.4f} "
              f"{np.mean(v50):8.4f} ± {np.std(v50, ddof=1):.4f} {fps_txt}")
    salida["resumen"] = resumen

    # 2. Por sesión y por clase (mAP@0,75, media de semillas)
    sesiones = sorted({sesion_de_clave(k) for k in claves})
    print("\n2) mAP@0,75 por sesión (media de semillas; entre paréntesis, nº de imágenes)")
    print(f"{'modelo':10s} " + " ".join(f"{s + ' (' + str(sum(sesion_de_clave(k) == s for k in claves)) + ')':>18s}" for s in sesiones))
    por_sesion = {}
    for m in args.modelos:
        fila = {}
        for ses in sesiones:
            sub = [k for k in claves if sesion_de_clave(k) == ses]
            fila[ses] = float(np.mean([dm.map_de_tabla(tablas[(m, s, 0.75)], sub, nc)[1] for s in args.semillas]))
        por_sesion[m] = fila
        print(f"{m:10s} " + " ".join(f"{fila[s]:18.4f}" for s in sesiones))
    salida["por_sesion"] = por_sesion

    print("\n   AP@0,75 por clase (media de semillas)")
    por_clase = {}
    for m in args.modelos:
        aps = np.mean([dm.map_de_tabla(tablas[(m, s, 0.75)], claves, nc)[0] for s in args.semillas], axis=0)
        por_clase[m] = dict(zip(nombres, map(float, aps)))
        print(f"{m:10s} " + " ".join(f"{n} {a:.4f}" for n, a in zip(nombres, aps)))
    salida["por_clase"] = por_clase

    # 3. Bootstrap pareado
    grupos = defaultdict(list)
    for k in claves:
        grupos[dm.clip_de_clave(k) if args.unidad == "clip" else k].append(k)
    unidades = sorted(grupos)
    rng = np.random.default_rng(args.seed)
    muestras = {m: np.empty(args.B) for m in args.modelos}
    for b in range(args.B):
        elegidas = rng.integers(0, len(unidades), len(unidades))
        sub = [k for i in elegidas for k in grupos[unidades[i]]]
        for m in args.modelos:
            muestras[m][b] = np.mean([dm.map_de_tabla(tablas[(m, s, 0.75)], sub, nc)[1]
                                      for s in args.semillas])
    print(f"\n3) Bootstrap pareado de la diferencia de mAP@0,75 "
          f"({args.B} remuestreos de {len(unidades)} {args.unidad}s de test, IC 95 %)")
    bootstrap = {}
    for a, b in combinations(args.modelos, 2):
        punto = np.mean(resumen[b]["mAP75"]) - np.mean(resumen[a]["mAP75"])
        d = muestras[b] - muestras[a]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = float(np.mean(d <= 0))
        bootstrap[f"{b} - {a}"] = {"diferencia": float(punto), "ic95": [float(lo), float(hi)],
                                   "prop_remuestreos_diferencia_<=0": p}
        veredicto = "el IC no incluye 0" if lo > 0 or hi < 0 else "el IC incluye 0: no hay diferencia clara"
        print(f"   {b} - {a}: {punto:+.4f}  IC95 [{lo:+.4f}, {hi:+.4f}]  ({veredicto})")
    salida["bootstrap"] = {"unidad": args.unidad, "B": args.B, "n_unidades": len(unidades),
                           "seed": args.seed, "comparaciones": bootstrap}

    destino = RAIZ / "results" / "comparacion_test.json"
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nGuardado en", destino)


if __name__ == "__main__":
    main()
