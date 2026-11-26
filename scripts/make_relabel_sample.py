#!/usr/bin/env python3
"""Elige 30 fotogramas al azar (10 de train, 10 de valid, 10 de test) para la
comprobación de consistencia del etiquetado. Es reproducible: misma semilla,
misma muestra. Escribe data/relabel_sample.csv.

Solo usa la librería estándar de Python.
"""
import csv
import random
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MANIFIESTO = RAIZ / "data" / "frames_manifest.csv"
SALIDA = RAIZ / "data" / "relabel_sample.csv"
SEMILLA = 42
POR_REPARTO = 10


def main():
    with open(MANIFIESTO, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    rng = random.Random(SEMILLA)
    elegidas = []
    for reparto in ("train", "valid", "test"):
        candidatas = sorted((r for r in filas if r["reparto"] == reparto),
                            key=lambda r: r["frame"])
        elegidas += rng.sample(candidatas, POR_REPARTO)
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "clip", "sesion", "reparto", "t_s"])
        w.writeheader()
        w.writerows(elegidas)
    for r in elegidas:
        print(r["reparto"], r["frame"])
    print("Escrito:", SALIDA)


if __name__ == "__main__":
    main()
