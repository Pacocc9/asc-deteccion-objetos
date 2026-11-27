#!/usr/bin/env python3
"""Ajuste del baseline HOG+SVM en valid (nunca en test), con un esfuerzo
comparable al de los YOLO, que usan sus valores por defecto.

Fase 1 (entrenamiento): C del SVM x tamaño de ventana, con los ajustes de
predicción por defecto. Fase 2 (predicción): paso entre escalas, paso de la
ventana y umbral de NMS, sobre el mejor modelo de la fase 1. Criterio: mAP@0,75
en valid. Todo con la semilla 0. Escribe results/hog_svm_ajuste_valid.json.

Uso:
  python scripts/tune_hog_svm.py --frames RUTA/frames
"""
import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import detection_metrics as dm

RAIZ = Path(__file__).resolve().parent.parent
BASE = [sys.executable, str(RAIZ / "scripts" / "baseline_hog_svm.py")]


def ejecutar(args):
    subprocess.run(BASE + args, check=True, stdout=subprocess.DEVNULL)


def map_valid(tag):
    _, aps, m, _, _ = dm.evaluar("valid", RAIZ / "predictions" / f"hog_svm{tag}_seed0" / "valid", 0.75)
    return m, aps


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--hilos", type=int, default=1)
    ap.add_argument("--Cs", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    ap.add_argument("--lados", type=int, nargs="+", default=[48, 64, 80])
    args = ap.parse_args()
    comun = ["--frames", args.frames, "--seed", "0", "--hilos", str(args.hilos)]
    registro = {"fase1": [], "fase2": []}
    destino = RAIZ / "results" / "hog_svm_ajuste_valid.json"
    destino.parent.mkdir(exist_ok=True)

    print("Fase 1: C x lado de ventana (predicción por defecto)")
    for C, lado in product(args.Cs, args.lados):
        tag = f"_C{C}_L{lado}"
        ejecutar(["train", *comun, "--tag", tag, "--C", str(C), "--lado", str(lado)])
        ejecutar(["predict", *comun, "--tag", tag, "--split", "valid"])
        m, aps = map_valid(tag)
        registro["fase1"].append({"C": C, "lado": lado, "mAP75_valid": m, "AP75": aps})
        print(f"  C={C:<6} lado={lado:<3} mAP@0,75 valid = {m:.4f}", flush=True)
        destino.write_text(json.dumps(registro, indent=2))
    mejor1 = max(registro["fase1"], key=lambda r: r["mAP75_valid"])
    tag = f"_C{mejor1['C']}_L{mejor1['lado']}"
    print(f"Mejor fase 1: C={mejor1['C']}, lado={mejor1['lado']}")

    print("Fase 2: escala x paso de ventana x NMS")
    for escala, paso, nms in product([1.05, 1.1], [4, 8], [0.3, 0.4, 0.5]):
        sub = f"{tag}_E{escala}_P{paso}_N{nms}"
        # se reutiliza el modelo de la fase 1: se copia con el nombre nuevo
        origen = RAIZ / "models" / f"hog_svm{tag}_seed0.joblib"
        (RAIZ / "models" / f"hog_svm{sub}_seed0.joblib").write_bytes(origen.read_bytes())
        ejecutar(["predict", *comun, "--tag", sub, "--split", "valid", "--escala", str(escala),
                  "--paso-ventana", str(paso), "--nms", str(nms)])
        m, aps = map_valid(sub)
        vel = json.loads((RAIZ / "results" / f"hog_svm{sub}_seed0_valid_velocidad.json").read_text())
        registro["fase2"].append({"escala": escala, "paso_ventana": paso, "nms": nms,
                                  "mAP75_valid": m, "AP75": aps, "fps": vel["fps"]})
        print(f"  escala={escala} paso={paso} nms={nms}: mAP@0,75 valid = {m:.4f}, {vel['fps']:.2f} FPS", flush=True)
        destino.write_text(json.dumps(registro, indent=2))
    mejor2 = max(registro["fase2"], key=lambda r: (r["mAP75_valid"], r["fps"]))
    registro["elegido"] = {"C": mejor1["C"], "lado": mejor1["lado"], **{k: mejor2[k] for k in
                           ("escala", "paso_ventana", "nms", "mAP75_valid", "fps")}}
    destino.write_text(json.dumps(registro, indent=2))
    print("Elegido:", registro["elegido"])


if __name__ == "__main__":
    main()
