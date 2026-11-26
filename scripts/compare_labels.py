#!/usr/bin/env python3
"""Compara dos juegos de etiquetas YOLO de las mismas imágenes: las originales
del dataset y las que hiciste de nuevo desde cero. Mide cuánto coinciden.

Solo usa la librería estándar de Python.

Uso:
  python scripts/compare_labels.py --a dataset --b RUTA_DEL_EXPORT_RECHECK
donde cada carpeta tiene data.yaml y una carpeta labels (o train/valid/test con
labels dentro, que es lo que exporta Roboflow). Solo se comparan los fotogramas
de data/relabel_sample.csv. Escribe data/relabel_comparison.csv.
"""
import argparse
import csv
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MUESTRA = RAIZ / "data" / "relabel_sample.csv"
SALIDA = RAIZ / "data" / "relabel_comparison.csv"


def clave(nombre_archivo):
    """'s1_clip01_t000-80_jpg.rf.<hash>.txt' -> 's1_clip01_t000-80'."""
    return re.split(r"_jpg\.rf\.", nombre_archivo)[0]


def leer_nombres(carpeta):
    texto = (carpeta / "data.yaml").read_text(encoding="utf-8")
    m = re.search(r"names:\s*\[(.*?)\]", texto, re.S)
    if m:
        return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]
    m = re.search(r"names:\s*\n((?:\s+\d+:.*\n?)+)", texto)
    if m:
        pares = re.findall(r"(\d+):\s*(\S+)", m.group(1))
        return [n.strip("'\"") for _, n in sorted(pares, key=lambda p: int(p[0]))]
    raise SystemExit(f"No encuentro 'names' en {carpeta / 'data.yaml'}")


def indexar(carpeta):
    """clave -> ruta del .txt, buscando en cualquier subcarpeta labels."""
    indice = {}
    for p in carpeta.rglob("*.txt"):
        if p.parent.name == "labels" or "labels" in p.parts:
            indice[clave(p.name)] = p
    return indice


def leer_cajas(ruta, nombres):
    cajas = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        partes = linea.split()
        if len(partes) < 5:
            continue
        c, x, y, w, h = int(partes[0]), *map(float, partes[1:5])
        cajas.append((nombres[c], x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return cajas


def iou(a, b):
    ix = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0.0, min(a[4], b[4]) - max(a[2], b[2]))
    inter = ix * iy
    area = lambda r: (r[3] - r[1]) * (r[4] - r[2])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def emparejar(a, b, umbral=0.5):
    """Empareja cajas de forma voraz por IoU descendente, sin mirar la clase."""
    candidatos = sorted(
        ((iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)),
        reverse=True,
    )
    usados_a, usados_b, pares = set(), set(), []
    for v, i, j in candidatos:
        if v < umbral:
            break
        if i in usados_a or j in usados_b:
            continue
        usados_a.add(i)
        usados_b.add(j)
        pares.append((i, j, v))
    return pares


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="etiquetas originales (carpeta con data.yaml)")
    ap.add_argument("--b", required=True, help="etiquetas re-hechas (carpeta con data.yaml)")
    args = ap.parse_args()
    ca, cb = Path(args.a), Path(args.b)
    na, nb = leer_nombres(ca), leer_nombres(cb)
    ia, ib = indexar(ca), indexar(cb)

    with open(MUESTRA, newline="", encoding="utf-8") as f:
        muestra = list(csv.DictReader(f))

    filas, tot = [], dict(a=0, b=0, m50=0, m75=0, cls=0, soloA=0, soloB=0, iou=0.0)
    for r in muestra:
        k = Path(r["frame"]).stem.replace(".", "-")
        if k not in ia or k not in ib:
            print(f"AVISO: {r['frame']} no está en {'A' if k not in ia else 'B'}")
            continue
        a, b = leer_cajas(ia[k], na), leer_cajas(ib[k], nb)
        pares = emparejar(a, b)
        m75 = sum(1 for _, _, v in pares if v >= 0.75)
        cls = sum(1 for i, j, _ in pares if a[i][0] == b[j][0])
        filas.append({"frame": r["frame"], "reparto": r["reparto"], "cajas_A": len(a),
                      "cajas_B": len(b), "emparejadas_iou50": len(pares),
                      "emparejadas_iou75": m75, "misma_clase": cls,
                      "solo_en_A": len(a) - len(pares), "solo_en_B": len(b) - len(pares)})
        tot["a"] += len(a); tot["b"] += len(b); tot["m50"] += len(pares)
        tot["m75"] += m75; tot["cls"] += cls
        tot["soloA"] += len(a) - len(pares); tot["soloB"] += len(b) - len(pares)
        tot["iou"] += sum(v for _, _, v in pares)

    if not filas:
        raise SystemExit("No se pudo comparar ninguna imagen.")
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    pct = lambda x, y: f"{100 * x / y:.1f} %" if y else "n/a"
    print(f"Imágenes comparadas: {len(filas)}")
    print(f"Cajas originales (A): {tot['a']} | re-hechas (B): {tot['b']}")
    print(f"Emparejadas con IoU >= 0,50: {tot['m50']} ({pct(tot['m50'], max(tot['a'], tot['b']))} de las cajas)")
    print(f"Emparejadas con IoU >= 0,75: {tot['m75']} ({pct(tot['m75'], max(tot['a'], tot['b']))})")
    print(f"IoU medio de las emparejadas: {tot['iou'] / tot['m50']:.3f}" if tot["m50"] else "IoU medio: n/a")
    print(f"Misma clase entre las emparejadas: {tot['cls']} ({pct(tot['cls'], tot['m50'])})")
    print(f"Cajas solo en A: {tot['soloA']} | solo en B: {tot['soloB']}")
    malas = [f for f in filas if f["solo_en_A"] or f["solo_en_B"] or f["misma_clase"] < f["emparejadas_iou50"]]
    if malas:
        print("Imágenes con diferencias:")
        for f in malas:
            print("  ", f["frame"], f"(A={f['cajas_A']}, B={f['cajas_B']}, emparejadas={f['emparejadas_iou50']})")
    print("Detalle:", SALIDA)


if __name__ == "__main__":
    main()
