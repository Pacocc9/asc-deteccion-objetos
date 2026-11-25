#!/usr/bin/env python3
"""Procesa los vídeos del proyecto: recorta cada sesión con una ventana fija
y extrae fotogramas separados por reparto (train / valid / test).

Solo usa la librería estándar de Python. Necesita ffmpeg y ffprobe en el PATH.

Pasos recomendados:
  1. python scripts/process_videos.py preview --videos-dir RUTA_A_LOS_VIDEOS
     -> crea previews/<sesion>.jpg con el recuadro del recorte en rojo.
  2. python scripts/process_videos.py frames --videos-dir RUTA --dry-run
     -> cuenta cuántos fotogramas saldrían sin escribir nada.
  3. python scripts/process_videos.py frames --videos-dir RUTA
     -> escribe frames/<reparto>/<clip>_t<segundo>.jpg y data/frames_manifest.csv

Regla crítica: el reparto se decide por VÍDEO (columna "reparto" de
data/sessions.csv), nunca por fotograma. Todos los fotogramas de un vídeo
van a la misma carpeta, para evitar fuga de datos.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SESIONES_CSV = RAIZ / "data" / "sessions.csv"
EXCLUIR_CSV = RAIZ / "data" / "exclude_ranges.csv"
RECORTES_JSON = RAIZ / "config" / "crops.json"
MANIFIESTO_CSV = RAIZ / "data" / "frames_manifest.csv"


def ejecutar(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def comprobar_herramientas():
    for herramienta in ("ffmpeg", "ffprobe"):
        try:
            subprocess.run([herramienta, "-version"], check=True, capture_output=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            sys.exit(
                f"No encuentro {herramienta}. Instálalo (en Windows: "
                "winget install Gyan.FFmpeg) y abre una terminal nueva."
            )


def dimensiones_en_pantalla(video):
    """Ancho y alto tal como se ven (teniendo en cuenta la rotación del iPhone)."""
    datos = json.loads(
        ejecutar(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
             "-of", "json", str(video)]
        )
    )
    flujo = datos["streams"][0]
    ancho, alto = int(flujo["width"]), int(flujo["height"])
    rotacion = 0
    for lado in flujo.get("side_data_list", []):
        if "rotation" in lado:
            rotacion = int(lado["rotation"])
    rotacion = rotacion or int(flujo.get("tags", {}).get("rotate", 0))
    if abs(rotacion) % 180 == 90:
        ancho, alto = alto, ancho
    return ancho, alto


def duracion(video):
    return float(
        ejecutar(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                  "-of", "csv=p=0", str(video)]).strip()
    )


def leer_sesiones():
    with open(SESIONES_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def leer_recortes():
    with open(RECORTES_JSON, encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def leer_exclusiones():
    """Rangos de tiempo (por clip) que hay que descartar, por ejemplo si sale una cabeza."""
    if not EXCLUIR_CSV.exists():
        return {}
    exclusiones = {}
    with open(EXCLUIR_CSV, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            exclusiones.setdefault(fila["clip"], []).append(
                (float(fila["inicio_s"]), float(fila["fin_s"]))
            )
    return exclusiones


def comprobar_videos(filas, carpeta):
    faltan = [f["video"] for f in filas if not (carpeta / f["video"]).exists()]
    if faltan:
        sys.exit("Faltan estos vídeos en " + str(carpeta) + ":\n  " + "\n  ".join(faltan))


def instantes(dur, por_clip, intervalo_min):
    """Instantes (en segundos) repartidos de forma uniforme por el clip."""
    n = max(1, min(por_clip, int(dur // intervalo_min)))
    paso = dur / n
    return [paso * (k + 0.5) for k in range(n)]


def filtro_recorte(r):
    return f"crop={r['w']}:{r['h']}:{r['x']}:{r['y']}"


def validar_recorte(sesion, r, ancho, alto, video):
    if r["x"] + r["w"] > ancho or r["y"] + r["h"] > alto:
        sys.exit(
            f"El recorte de {sesion} ({r}) se sale del vídeo {video} ({ancho}x{alto})."
        )


def cmd_preview(args):
    comprobar_herramientas()
    carpeta = Path(args.videos_dir)
    filas = leer_sesiones()
    comprobar_videos(filas, carpeta)
    recortes = leer_recortes()
    salida = Path(args.previews)
    salida.mkdir(parents=True, exist_ok=True)
    vistos = set()
    for fila in filas:
        sesion = fila["sesion"]
        if sesion in vistos or (args.sesion and sesion != args.sesion):
            continue
        vistos.add(sesion)
        video = carpeta / fila["video"]
        ancho, alto = dimensiones_en_pantalla(video)
        r = recortes[sesion]
        validar_recorte(sesion, r, ancho, alto, video)
        destino = salida / f"{sesion}.jpg"
        caja = f"drawbox=x={r['x']}:y={r['y']}:w={r['w']}:h={r['h']}:color=red:t=8"
        ejecutar(["ffmpeg", "-v", "error", "-y", "-ss", f"{duracion(video) * 0.4:.2f}",
                  "-i", str(video), "-frames:v", "1",
                  "-vf", f"{caja},scale=540:-1", "-q:v", "3", str(destino)])
        print(f"{sesion}: {destino}  (vídeo {ancho}x{alto}, recorte {r['w']}x{r['h']})")


def cmd_frames(args):
    comprobar_herramientas()
    carpeta = Path(args.videos_dir)
    filas = leer_sesiones()
    comprobar_videos(filas, carpeta)
    recortes = leer_recortes()
    exclusiones = leer_exclusiones()
    salida = Path(args.out)
    manifiesto = []
    totales = {"train": 0, "valid": 0, "test": 0}
    descartados = 0

    for fila in filas:
        if args.sesion and fila["sesion"] != args.sesion:
            continue
        video = carpeta / fila["video"]
        clip = Path(fila["video"]).stem
        reparto = fila["reparto"]
        if reparto not in totales:
            sys.exit(f"Reparto desconocido en {clip}: {reparto}")
        r = recortes[fila["sesion"]]
        ancho, alto = dimensiones_en_pantalla(video)
        validar_recorte(fila["sesion"], r, ancho, alto, video)
        dur = duracion(video)

        tiempos = instantes(dur, args.frames_por_clip, args.intervalo_min)
        conservar = []
        for k, t in enumerate(tiempos):
            if any(ini <= t <= fin for ini, fin in exclusiones.get(clip, [])):
                descartados += 1
            else:
                conservar.append((k, t))
        if not args.dry_run:
            # Una sola pasada por vídeo: un fotograma cada "paso" segundos,
            # empezando a medio paso. El fotograma k queda en t = paso*(k+0.5).
            paso = dur / len(tiempos)
            with tempfile.TemporaryDirectory() as tmp:
                ejecutar(["ffmpeg", "-v", "error", "-y", "-ss", f"{paso / 2:.3f}",
                          "-i", str(video),
                          "-vf", f"fps=1/{paso:.4f},{filtro_recorte(r)}",
                          "-frames:v", str(len(tiempos)), "-q:v", "2",
                          str(Path(tmp) / "%03d.jpg")])
                for k, t in conservar:
                    origen = Path(tmp) / f"{k + 1:03d}.jpg"
                    destino = salida / reparto / f"{clip}_t{t:06.2f}.jpg"
                    destino.parent.mkdir(parents=True, exist_ok=True)
                    if origen.exists():
                        shutil.move(str(origen), str(destino))
                    else:
                        # El último fotograma a veces no sale en la pasada única
                        # (el filtro fps no llega al final): se saca con un salto.
                        ejecutar(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}",
                                  "-i", str(video), "-frames:v", "1",
                                  "-vf", filtro_recorte(r), "-q:v", "2", str(destino)])
                        if not destino.exists():
                            sys.exit(f"ffmpeg no generó el fotograma {k + 1} de {clip}")
        for k, t in conservar:
            totales[reparto] += 1
            manifiesto.append({"frame": f"{clip}_t{t:06.2f}.jpg", "clip": clip,
                               "sesion": fila["sesion"], "reparto": reparto,
                               "t_s": f"{t:.2f}"})
        print(f"{clip}: {len(conservar)} fotogramas")

    print()
    print("Fotogramas por reparto:", totales, "| total:", sum(totales.values()))
    print("Descartados por la lista de exclusión:", descartados)
    if args.dry_run:
        print("(simulación: no se ha escrito nada)")
        return
    with open(MANIFIESTO_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "clip", "sesion", "reparto", "t_s"])
        w.writeheader()
        w.writerows(manifiesto)
    print("Manifiesto:", MANIFIESTO_CSV)
    print("Imágenes en:", salida.resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)

    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--videos-dir", required=True, help="carpeta con los 30 vídeos")
    comun.add_argument("--sesion", help="procesar solo una sesión (s1..s5)")

    p = sub.add_parser("preview", parents=[comun], help="dibuja el recorte sobre un fotograma")
    p.add_argument("--previews", default="previews")
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("frames", parents=[comun], help="recorta y extrae fotogramas")
    p.add_argument("--out", default="frames")
    p.add_argument("--frames-por-clip", type=int, default=24)
    p.add_argument("--intervalo-min", type=float, default=1.5,
                   help="separación mínima entre fotogramas del mismo clip (s)")
    p.add_argument("--dry-run", action="store_true", help="solo contar, sin escribir")
    p.set_defaults(func=cmd_frames)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
