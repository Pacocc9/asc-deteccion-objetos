#!/usr/bin/env python3
"""Métricas y figuras complementarias en test, a partir de las predicciones de
predictions/<modelo>_seed<s>/test y de las curvas de results/entrenamiento.

  - mAP@0,5:0,95 y precisión y recall por clase (punto de máximo F1, IoU 0,5)
  - recall por sesión en un punto de trabajo fijo, con intervalo bootstrap de la
    diferencia entre la sesión 5 (luz nueva) y las sesiones 1-4
  - curvas PR por clase (IoU 0,75), matriz de confusión de YOLO11n,
    curvas de entrenamiento y galería de fallos

Escribe results/metricas_extra_test.json y las figuras en report/figures.

Uso: python scripts/analysis_figures.py --frames RUTA/frames
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detection_metrics as dm

RAIZ = Path(__file__).resolve().parent.parent
FIG = RAIZ / "report" / "figures"
SERIE = ["#257de0", "#f47230", "#00b894"]
TEXTO, TEXTO2, REJILLA = "#1f1f1f", "#5c5c5c", "#e6e6e6"
MODELOS = {"hog_svm": "HOG + SVM", "yolo11n": "YOLO11n", "yolo11l": "YOLO11l"}
SEMILLAS = (0, 1, 2)
# Punto de trabajo fijo: el umbral por defecto de Ultralytics para los YOLO y la
# frontera de decisión del SVM (puntuación 0, confianza 0,5) para el baseline.
UMBRAL = {"hog_svm": 0.5, "yolo11n": 0.25, "yolo11l": 0.25}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def coma(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def curva_pr(tabla, claves, c):
    conf = np.concatenate([tabla[k][c][0] for k in claves])
    tp = np.concatenate([tabla[k][c][1] for k in claves]).astype(float)
    n_gt = sum(tabla[k][c][2] for k in claves)
    orden = np.argsort(-conf, kind="stable")
    tp, conf = tp[orden], conf[orden]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    return ctp / max(n_gt, 1), ctp / np.maximum(ctp + cfp, 1e-12), conf


def recall_en(tabla, claves, nc, umbral):
    acierto = total = 0
    for k in claves:
        for c in range(nc):
            conf, tp, n_gt = tabla[k][c]
            acierto += int(np.sum(tp & (conf >= umbral)))
            total += n_gt
    return acierto / total if total else float("nan"), acierto, total


def matriz_confusion(gt, pred, nc, umbral, iou_min=0.5):
    """Filas: clase real (+ fondo); columnas: clase predicha (+ fondo)."""
    m = np.zeros((nc + 1, nc + 1), dtype=int)
    for k, g in gt.items():
        p = pred.get(k, np.zeros((0, 6)))
        p = p[p[:, 1] >= umbral]
        usados = set()
        if len(g) and len(p):
            iou = dm.iou_matriz(dm._xyxy(g[:, 1:5]), dm._xyxy(p[:, 2:6]))
        for i in range(len(g)):
            j = None
            if len(p):
                cand = [jj for jj in np.argsort(-iou[i]) if jj not in usados and iou[i, jj] >= iou_min]
                j = cand[0] if cand else None
            if j is None:
                m[int(g[i, 0]), nc] += 1
            else:
                usados.add(j)
                m[int(g[i, 0]), int(p[j, 0])] += 1
        for j in range(len(p)):
            if j not in usados:
                m[nc, int(p[j, 0])] += 1
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--B", type=int, default=5000)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    nombres = dm.leer_nombres_clases()
    nc = len(nombres)
    gt = dm.leer_gt("test")
    claves = sorted(gt)
    umbrales_iou = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    pred, tablas = {}, {}
    for m in MODELOS:
        for s in SEMILLAS:
            pred[(m, s)] = dm.leer_pred(RAIZ / "predictions" / f"{m}_seed{s}" / "test")
            for u in umbrales_iou:
                tablas[(m, s, u)] = dm.tabla_de_emparejamientos(gt, pred[(m, s)], nc, u)
    salida = {"punto_de_trabajo": UMBRAL}

    # 1) mAP@0,5:0,95 y precisión/recall por clase en el punto de máximo F1 (IoU 0,5)
    print("1) mAP@0,5:0,95 y precisión / recall por clase (máximo F1, IoU 0,5), media de semillas")
    resumen = {}
    for m in MODELOS:
        mapas = [np.mean([dm.map_de_tabla(tablas[(m, s, u)], claves, nc)[1] for u in umbrales_iou])
                 for s in SEMILLAS]
        pr = defaultdict(list)
        for s in SEMILLAS:
            for c in range(nc):
                rec, prec, _ = curva_pr(tablas[(m, s, 0.5)], claves, c)
                f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
                i = int(np.argmax(f1)) if len(f1) else 0
                pr[nombres[c]].append((float(prec[i]) if len(prec) else 0.0,
                                       float(rec[i]) if len(rec) else 0.0))
        resumen[m] = {"mAP50_95": mapas,
                      "por_clase": {n: {"precision": float(np.mean([a for a, _ in v])),
                                        "recall": float(np.mean([b for _, b in v]))} for n, v in pr.items()}}
        print(f"   {MODELOS[m]:10s} mAP@0,5:0,95 = {np.mean(mapas):.4f} ± {np.std(mapas, ddof=1):.4f} | " +
              " | ".join(f"{n}: P {resumen[m]['por_clase'][n]['precision']:.3f} R {resumen[m]['por_clase'][n]['recall']:.3f}"
                         for n in nombres))
    salida["resumen"] = resumen

    # 2) Recall por sesión en el punto de trabajo fijo (IoU 0,5) y bootstrap de s5 frente a s1-s4
    print("\n2) Recall por sesión (IoU 0,5, punto de trabajo fijo), media de semillas")
    sesiones = sorted({k.split("_clip")[0] for k in claves})
    rec_ses = {}
    for m in MODELOS:
        fila = {}
        for ses in sesiones:
            sub = [k for k in claves if k.split("_clip")[0] == ses]
            fila[ses] = float(np.mean([recall_en(tablas[(m, s, 0.5)], sub, nc, UMBRAL[m])[0] for s in SEMILLAS]))
        rec_ses[m] = fila
        print(f"   {MODELOS[m]:10s} " + "  ".join(f"{ses} {fila[ses]:.3f}" for ses in sesiones))
    clips = defaultdict(list)
    for k in claves:
        clips[dm.clip_de_clave(k)].append(k)
    nuevos = sorted(c for c in clips if c.startswith("s5"))
    vistos = sorted(c for c in clips if not c.startswith("s5"))
    rng = np.random.default_rng(0)
    dif = {}
    for m in MODELOS:
        def rec_grupo(lista):
            sub = [k for c in lista for k in clips[c]]
            return np.mean([recall_en(tablas[(m, s, 0.5)], sub, nc, UMBRAL[m])[0] for s in SEMILLAS])
        punto = rec_grupo(nuevos) - rec_grupo(vistos)
        muestras = [rec_grupo(list(rng.choice(nuevos, len(nuevos)))) - rec_grupo(list(rng.choice(vistos, len(vistos))))
                    for _ in range(args.B)]
        lo, hi = np.percentile(muestras, [2.5, 97.5])
        dif[m] = {"diferencia": float(punto), "ic95": [float(lo), float(hi)]}
        print(f"   {MODELOS[m]:10s} recall s5 - (s1..s4) = {punto:+.3f}  IC95 [{lo:+.3f}, {hi:+.3f}]")
    salida["recall_por_sesion"] = rec_ses
    salida["recall_s5_menos_vistas"] = {"nota": "bootstrap de clips dentro de cada grupo (6 de s5, 4 de s1-s4)",
                                        **dif}

    # 3) Curvas PR por clase (IoU 0,75, semilla 0)
    fig, ejes = plt.subplots(1, nc, figsize=(7.0, 2.5), sharey=True)
    for c, ax in enumerate(ejes):
        for i, m in enumerate(MODELOS):
            rec, prec, _ = curva_pr(tablas[(m, 0, 0.75)], claves, c)
            env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
            ax.plot(np.r_[0, rec], np.r_[env[:1] if len(env) else [0], env], color=SERIE[i],
                    linewidth=2, label=MODELOS[m])
        ax.set_title(nombres[c], fontsize=9, color=TEXTO)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall")
        ax.grid(True, color=REJILLA, linewidth=0.8)
        ax.set_axisbelow(True)
    ejes[0].set_ylabel("Precisión")
    ejes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.05, 0.45))
    fig.tight_layout()
    fig.savefig(FIG / "curvas_pr.pdf")
    plt.close(fig)

    # 4) Matriz de confusión de YOLO11n (semilla 0, confianza >= 0,25, IoU >= 0,5)
    mc = matriz_confusion(gt, pred[("yolo11n", 0)], nc, UMBRAL["yolo11n"])
    salida["matriz_confusion_yolo11n_seed0"] = {"filas_real": nombres + ["fondo"],
                                                "columnas_predicha": nombres + ["fondo"], "valores": mc.tolist()}
    etiquetas = nombres + ["fondo"]
    fig, ax = plt.subplots(figsize=(3.9, 3.3))
    rampa = matplotlib.colors.LinearSegmentedColormap.from_list("azul", ["#ffffff", "#84b9f3", "#1757ac"])
    norm = mc / np.maximum(mc.sum(axis=1, keepdims=True), 1)
    norm[nc, :] = mc[nc, :] / max(mc[nc, :].sum(), 1)
    ax.imshow(norm, cmap=rampa, vmin=0, vmax=1)
    for i in range(nc + 1):
        for j in range(nc + 1):
            if i == nc and j == nc:
                continue
            ax.text(j, i, str(mc[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if norm[i, j] > 0.55 else TEXTO)
    ax.set_xticks(range(nc + 1), etiquetas, rotation=30, ha="right")
    ax.set_yticks(range(nc + 1), etiquetas)
    ax.set_xlabel("Predicha")
    ax.set_ylabel("Real")
    for lado in ax.spines.values():
        lado.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "matriz_confusion.pdf")
    plt.close(fig)

    # 5) Curvas de entrenamiento (media y rango de las semillas)
    fig, ejes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for i, (m, col) in enumerate([("yolo11n", SERIE[1]), ("yolo11l", SERIE[2])]):
        series = defaultdict(dict)
        for s in SEMILLAS:
            with open(RAIZ / "results" / "entrenamiento" / f"{m}_seed{s}_results.csv", newline="") as f:
                for r in csv.DictReader(f):
                    r = {k.strip(): v for k, v in r.items()}
                    e = int(float(r["epoch"]))
                    series["map"].setdefault(e, []).append(float(r["metrics/mAP50-95(B)"]))
                    series["tr"].setdefault(e, []).append(float(r["train/box_loss"]))
                    series["va"].setdefault(e, []).append(float(r["val/box_loss"]))
        for ax, clave, estilo in ((ejes[0], "tr", "-"), (ejes[0], "va", "--"), (ejes[1], "map", "-")):
            ep = sorted(series[clave])
            med = [np.mean(series[clave][e]) for e in ep]
            ax.plot(ep, med, estilo, color=col, linewidth=1.6,
                    label=f"{MODELOS[m]} {'train' if clave == 'tr' else 'valid'}" if ax is ejes[0] else MODELOS[m])
            ax.fill_between(ep, [min(series[clave][e]) for e in ep], [max(series[clave][e]) for e in ep],
                            color=col, alpha=0.18, linewidth=0)
    ejes[0].set_ylabel("Pérdida de caja")
    ejes[1].set_ylabel("mAP@0,5:0,95 en valid")
    for ax in ejes:
        ax.set_xlabel("Época")
        ax.grid(True, color=REJILLA, linewidth=0.8)
        ax.set_axisbelow(True)
    ejes[0].legend(frameon=False, fontsize=7.5)
    ejes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "curvas_entrenamiento.pdf")
    plt.close(fig)

    # 6) Galería de fallos de YOLO11n (semilla 0)
    casos = [("s5_natural_clip04_t014-85", "Cuchillo tomado\npor destornillador"),
             ("s5_natural_clip03_t004-93", "Bolígrafo tomado\npor destornillador"),
             ("s5_natural_clip02_t022-65", "Objetos amontonados\nmal detectados"),
             ("s3_tenue_clip06_t024-30", "Destornillador tapado\npor el brazo")]
    p0 = pred[("yolo11n", 0)]
    fig, ejes = plt.subplots(1, len(casos), figsize=(7.0, 2.9))
    for ax, (k, titulo) in zip(ejes, casos):
        ruta = Path(args.frames) / "test" / (k[:k.rfind("-")] + "." + k[k.rfind("-") + 1:] + ".jpg")
        img = cv2.cvtColor(cv2.imread(str(ruta)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        for c, x, y, bw, bh in gt.get(k, []):
            cv2.rectangle(img, (int((x - bw / 2) * w), int((y - bh / 2) * h)),
                          (int((x + bw / 2) * w), int((y + bh / 2) * h)), (0, 170, 0), 6)
        for c, conf, x, y, bw, bh in p0.get(k, np.zeros((0, 6))):
            if conf < UMBRAL["yolo11n"]:
                continue
            cv2.rectangle(img, (int((x - bw / 2) * w), int((y - bh / 2) * h)),
                          (int((x + bw / 2) * w), int((y + bh / 2) * h)), (230, 30, 30), 5)
            cv2.putText(img, f"{nombres[int(c)][:6]} {conf:.2f}", (int((x - bw / 2) * w), max(40, int((y - bh / 2) * h) - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (230, 30, 30), 4)
        ax.imshow(img)
        ax.set_title(titulo, fontsize=7.5, color=TEXTO)
        ax.axis("off")
    manejadores = [plt.Line2D([], [], color="#00aa00", linewidth=3, label="etiqueta real"),
                   plt.Line2D([], [], color="#e61e1e", linewidth=3, label="predicción de YOLO11n")]
    fig.legend(handles=manejadores, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(FIG / "galeria_fallos.jpg", dpi=200, pil_kwargs={"quality": 88})
    plt.close(fig)

    destino = RAIZ / "results" / "metricas_extra_test.json"
    destino.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nMatriz de confusión YOLO11n (filas real, columnas predicha):", etiquetas)
    print(mc)
    print("Guardado en", destino, "y figuras en", FIG)


if __name__ == "__main__":
    main()
