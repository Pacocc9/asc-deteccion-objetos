#!/usr/bin/env python3
"""Regla de alerta: avisa cuando una tijera, un destornillador o una taza se
queda fuera de la bandeja.

Tres pasos, para no repetir lo caro:

  detect    Pasa YOLO11n con seguimiento (ByteTrack) por los vídeos completos,
            recortados igual que el dataset, y guarda cada detección en
            results/alerts/raw/<clip>.csv. Es lo único que necesita el modelo.
  evaluate  Aplica la regla sobre esas detecciones, ajusta sus parámetros con
            los clips de valid y la mide una sola vez en test, comparando con
            los eventos anotados a mano en data/alert_events.csv.
  render    Dibuja un clip con las cajas, la bandeja y los avisos (para el vídeo).

La regla: un objeto seguido está fuera si el centro de su caja cae fuera del
contorno de la bandeja (config/trays.json). Si un objeto de una clase sigue
fuera N fotogramas seguidos, salta un aviso de esa clase. El aviso se apaga
cuando ningún objeto de esa clase se ve fuera durante 1 s. Como en la escena
hay una sola unidad de cada clase, el aviso se lleva por clase.

Necesita: numpy, opencv-python y, solo para detect, ultralytics. Y ffmpeg.

Uso:
  python scripts/alert.py detect   --videos-dir RUTA --pesos runs/yolo11n_seed0/weights/best.pt
  python scripts/alert.py evaluate
  python scripts/alert.py render   --videos-dir RUTA --clip s5_natural_clip05
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "results" / "alerts"
CRUDO = SALIDA / "raw"
LADO_MAX = 640
NOMBRES = ["destornillador", "taza", "tijeras"]
TOLERANCIA_S = 1.0     # margen al casar avisos con eventos
APAGADO_S = 1.0        # sin verse fuera durante este tiempo, el aviso se apaga


# ---------------------------------------------------------------- utilidades

def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def clips_de(reparto):
    with open(RAIZ / "data" / "sessions.csv", newline="", encoding="utf-8") as f:
        return [(Path(r["video"]).stem, r["sesion"]) for r in csv.DictReader(f)
                if r["reparto"] == reparto]


def sesion_de(clip):
    for rep in ("valid", "test", "train"):
        for c, s in clips_de(rep):
            if c == clip:
                return s
    raise SystemExit(f"Clip desconocido: {clip}")


def fps_del_video(video):
    salida = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=avg_frame_rate", "-of", "default=nw=1:nk=1",
                             str(video)], capture_output=True, text=True, check=True).stdout
    num, den = salida.strip().splitlines()[0].strip(",").split("/")
    return float(num) / float(den)


def fotogramas(video, recorte, paso):
    """Genera (indice, t_s, imagen BGR) recortada y reducida a LADO_MAX, uno de cada 'paso'."""
    fps = fps_del_video(video)
    s = min(1.0, LADO_MAX / max(recorte["w"], recorte["h"]))
    w, h = int(round(recorte["w"] * s / 2) * 2), int(round(recorte["h"] * s / 2) * 2)
    filtro = (f"crop={recorte['w']}:{recorte['h']}:{recorte['x']}:{recorte['y']},"
              f"fps={fps / paso:.6f},scale={w}:{h}")
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf", filtro,
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE)
    tam = w * h * 3
    i = 0
    while True:
        datos = proc.stdout.read(tam)
        if len(datos) < tam:
            break
        yield i, i * paso / fps, np.frombuffer(datos, np.uint8).reshape(h, w, 3)
        i += 1
    proc.wait()


def bandeja(clip):
    return np.array(leer_json(RAIZ / "config" / "trays.json")[clip], dtype=np.float32)


def fuera(poligono, x, y):
    return cv2.pointPolygonTest(poligono.reshape(-1, 1, 2), (float(x), float(y)), False) < 0


# ---------------------------------------------------------------- detect

def cmd_detect(args):
    from ultralytics import YOLO
    import torch
    if args.hilos:
        torch.set_num_threads(args.hilos)
    recortes = leer_json(RAIZ / "config" / "crops.json")
    clips = args.clips or [c for c, _ in clips_de("valid") + clips_de("test")]
    CRUDO.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        video = Path(args.videos_dir) / f"{clip}.mov"
        if not video.exists():
            raise SystemExit(f"No encuentro {video}")
        modelo = YOLO(args.pesos)          # modelo nuevo por clip: el seguidor empieza de cero
        filas, n = [], 0
        for i, t, img in fotogramas(video, recortes[sesion_de(clip)], args.paso):
            r = modelo.track(img, persist=True, tracker="bytetrack.yaml", conf=args.conf,
                             iou=0.6, imgsz=640, device=args.device, verbose=False)[0]
            b = r.boxes
            ids = b.id.int().tolist() if b.id is not None else [-1] * len(b)
            for tid, c, p, (x, y, w, h) in zip(ids, b.cls.int().tolist(), b.conf.tolist(),
                                               b.xywhn.tolist()):
                filas.append([i, f"{t:.3f}", tid, c, f"{p:.4f}",
                              f"{x:.5f}", f"{y:.5f}", f"{w:.5f}", f"{h:.5f}"])
            n += 1
        with open(CRUDO / f"{clip}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t_s", "track", "clase", "conf", "xc", "yc", "w", "h"])
            w.writerows(filas)
        (CRUDO / f"{clip}.json").write_text(json.dumps({"fotogramas": n, "paso": args.paso,
                                                        "conf_min": args.conf}))
        print(f"{clip}: {n} fotogramas, {len(filas)} detecciones")


# ---------------------------------------------------------------- regla

def cargar_crudo(clip):
    p = CRUDO / f"{clip}.csv"
    if not p.exists():
        raise SystemExit(f"Faltan las detecciones de {clip}: ejecuta antes 'detect'")
    meta = json.loads((CRUDO / f"{clip}.json").read_text())
    por_frame = defaultdict(list)
    tiempos = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = int(r["frame"])
            tiempos[k] = float(r["t_s"])
            por_frame[k].append((int(r["track"]), int(r["clase"]), float(r["conf"]),
                                 float(r["xc"]), float(r["yc"]), float(r["w"]), float(r["h"])))
    n = meta["fotogramas"]
    dt = None
    if len(tiempos) >= 2:
        ks = sorted(tiempos)
        dt = (tiempos[ks[-1]] - tiempos[ks[0]]) / (ks[-1] - ks[0]) if ks[-1] != ks[0] else None
    if dt is None:
        dt = meta["paso"] / 30.0
    return por_frame, n, dt


def aplicar_regla(por_frame, n, dt, poligono, N, conf):
    """Devuelve la lista de avisos (clase, t_inicio, t_fin) y el estado por fotograma."""
    racha = defaultdict(int)            # track -> fotogramas seguidos fuera
    activo = {}                         # clase -> t_inicio del aviso
    ultimo_fuera = {}                   # clase -> último fotograma visto fuera
    avisos, estado = [], []
    apagado = max(1, int(round(APAGADO_S / dt)))
    for k in range(n):
        vistos = set()
        fuera_ahora = set()
        for tid, c, p, x, y, _, _ in por_frame.get(k, []):
            if p < conf:
                continue
            clave = tid if tid >= 0 else (c, round(x, 2), round(y, 2))
            vistos.add(clave)
            if fuera(poligono, x, y):
                racha[clave] += 1
                ultimo_fuera[c] = k
                if racha[clave] >= N:
                    fuera_ahora.add(c)
            else:
                racha[clave] = 0
        for clave in list(racha):
            if clave not in vistos:
                racha[clave] = 0
        for c in fuera_ahora:
            if c not in activo:
                activo[c] = k * dt
        for c in list(activo):
            if k - ultimo_fuera.get(c, -10 ** 9) >= apagado:
                avisos.append((c, activo.pop(c), k * dt))
        estado.append(set(activo))
    for c, t0 in activo.items():
        avisos.append((c, t0, n * dt))
    return avisos, estado


# ---------------------------------------------------------------- evaluación

def leer_eventos():
    eventos = defaultdict(list)
    con_anotacion = set()
    with open(RAIZ / "data" / "alert_events.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            con_anotacion.add(r["clip"])
            if not r["objeto"]:
                continue
            if r["objeto"] not in NOMBRES:
                raise SystemExit(f"Objeto desconocido en alert_events.csv: {r}")
            ini, fin = float(r["inicio_s"]), float(r["fin_s"])
            if fin <= ini:
                raise SystemExit(f"Evento con fin antes del inicio, corrígelo: {r}")
            eventos[r["clip"]].append({"clase": NOMBRES.index(r["objeto"]), "ini": ini,
                                       "fin": fin, "borde": "borde" in (r["nota"] or "")})
    return eventos, con_anotacion


def casar(avisos, eventos):
    """Cuenta eventos detectados, falsos avisos y retrasos. Los eventos 'borde' no puntúan."""
    det, perdidos, falsos, retrasos = 0, 0, 0, []
    usados = set()
    for ev in eventos:
        cand = [i for i, (c, t0, t1) in enumerate(avisos)
                if c == ev["clase"] and ev["ini"] - TOLERANCIA_S <= t0 <= ev["fin"] + TOLERANCIA_S]
        if cand:
            i = min(cand, key=lambda j: avisos[j][1])
            usados.update(cand)
            if not ev["borde"]:
                det += 1
                retrasos.append(max(0.0, avisos[i][1] - ev["ini"]))
        elif not ev["borde"]:
            perdidos += 1
    for i, (c, t0, t1) in enumerate(avisos):
        if i in usados:
            continue
        # un aviso que se solapa con un evento 'borde' de su clase no cuenta como falso
        if any(ev["borde"] and ev["clase"] == c and t0 <= ev["fin"] + TOLERANCIA_S
               and t1 >= ev["ini"] - TOLERANCIA_S for ev in eventos):
            continue
        falsos += 1
    return det, perdidos, falsos, retrasos


def medir(clips, eventos, N, conf, cache):
    det = perd = falsos = 0
    retrasos, minutos = [], 0.0
    por_clip = {}
    for clip in clips:
        por_frame, n, dt = cache[clip]
        avisos, _ = aplicar_regla(por_frame, n, dt, bandeja(clip), N, conf)
        d, p, f, r = casar(avisos, eventos.get(clip, []))
        det, perd, falsos = det + d, perd + p, falsos + f
        retrasos += r
        minutos += n * dt / 60
        por_clip[clip] = {"detectados": d, "perdidos": p, "falsos": f,
                          "avisos": [(NOMBRES[c], round(a, 2), round(b, 2)) for c, a, b in avisos]}
    total = det + perd
    recall = det / total if total else float("nan")
    precision = det / (det + falsos) if det + falsos else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if det else 0.0
    return {"N": N, "conf": conf, "eventos": total, "detectados": det, "perdidos": perd,
            "recall": recall, "falsos": falsos, "falsos_por_min": falsos / minutos if minutos else 0,
            "precision": precision, "f1": f1, "minutos": minutos,
            "retraso_mediana_s": float(np.median(retrasos)) if retrasos else float("nan"),
            "retraso_media_s": float(np.mean(retrasos)) if retrasos else float("nan"),
            "por_clip": por_clip}


def cmd_evaluate(args):
    eventos, anotados = leer_eventos()
    valid = [c for c, _ in clips_de("valid")]
    test = [c for c, _ in clips_de("test")]
    faltan = [c for c in valid + test if c not in anotados]
    if faltan:
        raise SystemExit(f"Faltan anotaciones en data/alert_events.csv para: {faltan}")
    cache = {c: cargar_crudo(c) for c in valid + test}
    dt = cache[valid[0]][2]
    rejilla_N = sorted({max(1, int(round(s / dt))) for s in args.segundos})
    print(f"Paso entre fotogramas analizados: {dt:.3f} s")
    print("\n1) Ajuste en valid (se elige el mayor F1; a igualdad, el menor N)")
    print(f"{'N':>4s} {'seg':>5s} {'conf':>5s} {'recall':>7s} {'falsos/min':>11s} {'F1':>6s}")
    resultados = []
    for N, conf in product(rejilla_N, args.confs):
        m = medir(valid, eventos, N, conf, cache)
        resultados.append(m)
        print(f"{N:4d} {N * dt:5.2f} {conf:5.2f} {m['recall']:7.3f} {m['falsos_por_min']:11.2f} {m['f1']:6.3f}")
    mejor = max(resultados, key=lambda m: (m["f1"], -m["N"], m["conf"]))
    print(f"\nElegido: N = {mejor['N']} fotogramas ({mejor['N'] * dt:.2f} s), conf >= {mejor['conf']}")

    final = medir(test, eventos, mejor["N"], mejor["conf"], cache)
    print("\n2) Resultado en test (una sola vez, con los parámetros de valid)")
    print(f"   Eventos detectados: {final['detectados']} de {final['eventos']} "
          f"(recall {final['recall']:.3f}); eventos 'borde' excluidos del recuento")
    print(f"   Falsos avisos: {final['falsos']} en {final['minutos']:.1f} min "
          f"= {final['falsos_por_min']:.2f} por minuto")
    print(f"   Retraso: mediana {final['retraso_mediana_s']:.2f} s, media {final['retraso_media_s']:.2f} s")
    print("   Por clip:")
    for clip, v in final["por_clip"].items():
        print(f"     {clip:20s} detectados {v['detectados']}, perdidos {v['perdidos']}, falsos {v['falsos']}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "evaluacion.json").write_text(json.dumps(
        {"paso_s": dt, "rejilla_valid": [{k: v for k, v in m.items() if k != "por_clip"} for m in resultados],
         "elegido": {"N": mejor["N"], "conf": mejor["conf"], "segundos": mejor["N"] * dt},
         "valid": mejor, "test": final}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nGuardado en", SALIDA / "evaluacion.json")


# ---------------------------------------------------------------- render

def cmd_render(args):
    recortes = leer_json(RAIZ / "config" / "crops.json")
    ev = json.loads((SALIDA / "evaluacion.json").read_text(encoding="utf-8"))
    N, conf = ev["elegido"]["N"], ev["elegido"]["conf"]
    por_frame, n, dt = cargar_crudo(args.clip)
    pol = bandeja(args.clip)
    _, estado = aplicar_regla(por_frame, n, dt, pol, N, conf)
    video = Path(args.videos_dir) / f"{args.clip}.mov"
    meta = json.loads((CRUDO / f"{args.clip}.json").read_text())
    destino = SALIDA / f"{args.clip}_alertas.mp4"
    escritor = None
    colores = [(0, 200, 255), (255, 160, 0), (0, 220, 0)]
    for k, t, img in fotogramas(video, recortes[sesion_de(args.clip)], meta["paso"]):
        if k >= n:
            break
        h, w = img.shape[:2]
        if escritor is None:
            escritor = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), 1 / dt, (w, h))
        img = img.copy()
        cv2.polylines(img, [(pol * [w, h]).astype(np.int32)], True, (255, 255, 255), 2)
        for tid, c, p, x, y, bw, bh in por_frame.get(k, []):
            if p < conf:
                continue
            color = (0, 0, 255) if fuera(pol, x, y) else colores[c]
            p1 = (int((x - bw / 2) * w), int((y - bh / 2) * h))
            p2 = (int((x + bw / 2) * w), int((y + bh / 2) * h))
            cv2.rectangle(img, p1, p2, color, 2)
            cv2.circle(img, (int(x * w), int(y * h)), 4, color, -1)
            cv2.putText(img, f"{NOMBRES[c]} #{tid} {p:.2f}", (p1[0], max(14, p1[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if estado[k]:
            texto = "AVISO: " + ", ".join(NOMBRES[c] for c in sorted(estado[k])) + " fuera"
            cv2.rectangle(img, (0, 0), (w, 36), (0, 0, 200), -1)
            cv2.putText(img, texto, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        escritor.write(img)
    if escritor:
        escritor.release()
    print("Vídeo:", destino)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    p = sub.add_parser("detect")
    p.add_argument("--videos-dir", required=True)
    p.add_argument("--pesos", required=True)
    p.add_argument("--clips", nargs="+", help="por defecto, los de valid y test")
    p.add_argument("--paso", type=int, default=2, help="analizar 1 de cada 'paso' fotogramas")
    p.add_argument("--conf", type=float, default=0.25, help="confianza mínima que se guarda")
    p.add_argument("--device", default="cpu")
    p.add_argument("--hilos", type=int, default=0, help="0 = los que decida torch")
    p.set_defaults(func=cmd_detect)
    p = sub.add_parser("evaluate")
    p.add_argument("--segundos", type=float, nargs="+", default=[0.33, 0.67, 1.0, 1.5, 2.0, 3.0],
                   help="valores de N a probar, en segundos")
    p.add_argument("--confs", type=float, nargs="+", default=[0.25, 0.4, 0.5, 0.6])
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("render")
    p.add_argument("--videos-dir", required=True)
    p.add_argument("--clip", required=True)
    p.set_defaults(func=cmd_render)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
