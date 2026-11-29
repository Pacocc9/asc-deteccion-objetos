#!/usr/bin/env python3
"""Figuras del informe que no necesitan las predicciones: reparto por sesión,
ejemplos etiquetados y velocidad frente a precisión. Las escribe en report/figures.

Uso: python scripts/make_figures.py --frames RUTA/frames
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detection_metrics as dm

RAIZ = Path(__file__).resolve().parent.parent
FIG = RAIZ / "report" / "figures"
SERIE = ["#257de0", "#f47230", "#00b894"]   # paleta categórica validada (azul, naranja, aqua)
TEXTO, TEXTO2, REJILLA = "#1f1f1f", "#5c5c5c", "#e6e6e6"
SESIONES = {"s1": "s1 fuerte", "s2_lampara": "s2 lámpara", "s3_tenue": "s3 tenue",
            "s4_manta": "s4 manta", "s5_natural": "s5 natural"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def figura_reparto():
    cuenta = Counter()
    for rep in ("train", "valid", "test"):
        for k in dm.leer_gt(rep):
            cuenta[(k.split("_clip")[0], rep)] += 1
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    x = np.arange(len(SESIONES))
    base = np.zeros(len(SESIONES))
    for i, rep in enumerate(("train", "valid", "test")):
        v = np.array([cuenta[(s, rep)] for s in SESIONES])
        ax.bar(x, v, 0.62, bottom=base, color=SERIE[i], label=rep, edgecolor="white", linewidth=1.5)
        for xi, (b, h) in enumerate(zip(base, v)):
            if h >= 12:
                ax.text(xi, b + h / 2, str(h), ha="center", va="center", color="white", fontsize=8,
                        fontweight="bold")
        base += v
    ax.set_xticks(x, list(SESIONES.values()))
    ax.set_ylabel("Imágenes")
    ax.yaxis.grid(True, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.15))
    fig.tight_layout()
    fig.savefig(FIG / "reparto_sesiones.pdf")
    plt.close(fig)


def figura_muestras(frames):
    elegidas = ["train/s1_clip02_t015.33.jpg", "train/s2_lampara_clip01_t010.85.jpg",
                "train/s3_tenue_clip03_t012.50.jpg", "train/s4_manta_clip02_t020.00.jpg",
                "test/s5_natural_clip05_t020.00.jpg"]
    nombres = dm.leer_nombres_clases()
    paneles = []
    for rel in elegidas:
        rep, nombre = rel.split("/")
        k = dm.clave_de_fotograma(nombre)
        gt = dm.leer_gt(rep)
        if k not in gt:   # si el instante exacto no existe, se toma el fotograma más cercano del clip
            clip = k.split("_t")[0]
            cand = sorted(c for c in gt if c.startswith(clip + "_t"))
            k = cand[len(cand) // 2]
        ruta = Path(frames) / rep / (k[:k.rfind("-")] + "." + k[k.rfind("-") + 1:] + ".jpg")
        img = cv2.imread(str(ruta))
        h, w = img.shape[:2]
        for c, x, y, bw, bh in gt[k]:
            col = tuple(int(SERIE[int(c)][i:i + 2], 16) for i in (5, 3, 1))
            p1 = (int((x - bw / 2) * w), int((y - bh / 2) * h))
            p2 = (int((x + bw / 2) * w), int((y + bh / 2) * h))
            cv2.rectangle(img, p1, p2, col, 6)
        alto = 700
        img = cv2.resize(img, (int(w * alto / h), alto), interpolation=cv2.INTER_AREA)
        paneles.append((k.split("_clip")[0], cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    fig, ejes = plt.subplots(1, len(paneles), figsize=(7.0, 1.95),
                             gridspec_kw={"width_ratios": [p[1].shape[1] for p in paneles]})
    for ax, (ses, img) in zip(ejes, paneles):
        ax.imshow(img)
        ax.set_title(SESIONES[ses], fontsize=8, color=TEXTO)
        ax.axis("off")
    manejadores = [plt.Line2D([], [], color=SERIE[i], linewidth=3, label=n) for i, n in enumerate(nombres)]
    fig.legend(handles=manejadores, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 0.97), w_pad=0.3)
    fig.savefig(FIG / "muestras_etiquetadas.jpg", dpi=220, pil_kwargs={"quality": 88})
    plt.close(fig)


def figura_velocidad():
    comp = json.loads((RAIZ / "results" / "comparacion_test.json").read_text(encoding="utf-8"))
    etiquetas = {"hog_svm": "HOG + SVM", "yolo11n": "YOLO11n", "yolo11l": "YOLO11l"}
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for i, m in enumerate(comp["modelos"]):
        r = comp["resumen"][m]
        fps, ap = np.mean(r["fps"]), np.mean(r["mAP75"])
        ax.errorbar(fps, ap, yerr=np.std(r["mAP75"], ddof=1), fmt="o", color=SERIE[i], markersize=8,
                    capsize=3, linewidth=1.5, markeredgecolor="white", markeredgewidth=1.5)
        texto = f"{etiquetas[m]}\n{ap:.3f} · {fps:.1f} FPS".replace(".", ",")
        ax.annotate(texto, (fps, ap), textcoords="offset points",
                    xytext=(9, -4 if m != "yolo11l" else -22), fontsize=8, color=TEXTO)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 60)
    ax.set_xticks([0.3, 1, 3, 10, 30], ["0,3", "1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.1f}".replace(".", ",") for v in np.linspace(0, 1, 6)])
    ax.set_ylim(0, 1)
    ax.axvspan(15, 60, color="#f2f2f2", zorder=0)
    ax.text(16, 0.05, "tiempo real\n(≥ 15 FPS)", fontsize=7.5, color=TEXTO2)
    ax.set_xlabel("FPS en CPU, 1 hilo (escala logarítmica)")
    ax.set_ylabel("mAP@0,75 en test")
    ax.yaxis.grid(True, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "velocidad_precision.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    figura_reparto()
    figura_muestras(args.frames)
    figura_velocidad()
    print("Figuras en", FIG)


if __name__ == "__main__":
    main()
