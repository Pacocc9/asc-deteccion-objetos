"""Segunda versión del vídeo: más sobria. Fondo oscuro, imágenes y vídeos propios
a pantalla completa y rótulos sencillos abajo, sin tarjetas ni etiquetas de colores."""
import base64, os, subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

V = Path(__file__).resolve().parent
REPO = Path("/home/claude/asc-deteccion-objetos")
FR = Path("/home/claude/work/frames")
VID = Path("/home/claude/work/videos")
W, H = 1280, 720
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30"]


def b64(p):
    ext = "png" if str(p).endswith(".png") else "jpeg"
    return f"data:image/{ext};base64," + base64.b64encode(Path(p).read_bytes()).decode()


BASE = """<html><head><meta charset='utf-8'><style>
*{margin:0;padding:0;box-sizing:border-box}
body{width:1280px;height:720px;background:transparent;font-family:'DejaVu Sans',sans-serif;color:#fff;overflow:hidden;position:relative}
.rotulo{position:absolute;left:0;right:0;bottom:0;padding:28px 56px 30px;background:linear-gradient(to top,rgba(0,0,0,.78),rgba(0,0,0,.55) 70%,rgba(0,0,0,0))}
.t{font-size:34px;font-weight:bold;line-height:1.2}
.s{font-size:21px;margin-top:8px;color:#e6e6e6;line-height:1.35}
</style></head><body>%s</body></html>"""


def rotulo(t, s=""):
    return BASE.replace('%s', f"<div class='rotulo'><div class='t'>{t}</div>{f'<div class=s>{s}</div>' if s else ''}</div>")


OVERLAYS = {
    "s1": rotulo("¿Se ha quedado algo fuera de la bandeja?",
                 "Avisar si las tijeras, el destornillador o la taza salen de la bandeja, sin confundirlos con las pinzas, el cuchillo o el vaso."),
    "s2": rotulo("30 vídeos, 5 sesiones, 708 imágenes etiquetadas",
                 "Cada sesión con otra luz o fondo. Reparto por vídeo, y la luz natural (derecha) solo en test."),
    "s3": rotulo("HOG + SVM frente a dos YOLO, 3 semillas cada uno",
                 "YOLO11n: 0,90 de mAP@0,75 frente a 0,24 del clásico, y 7 veces más rápido que YOLO11l con la misma precisión."),
    "s4": rotulo("La alerta en un vídeo de test",
                 "Seguimiento entre fotogramas: 14 de 15 eventos detectados, un falso aviso cada 3 minutos."),
    "s5": rotulo("Falso aviso: eso no es un destornillador", "Es el cuchillo, fuera de la bandeja. Confundir el cuchillo con el destornillador es el fallo más frecuente del modelo."),
}

# Escena 2: tira con un fotograma sin cajas de cada sesión, sobre fondo oscuro
SESIONES = ["train/s1_clip01_t000.80.jpg", "train/s2_lampara_clip01_t001.17.jpg",
            "train/s3_tenue_clip03_t012.50.jpg", "train/s4_manta_clip01_t000.90.jpg",
            "test/s5_natural_clip05_t001.21.jpg"]


def existe(rel):
    p = FR / rel
    if p.exists():
        return p
    pref = rel.split("_t")[0]
    cand = sorted((FR / rel.split("/")[0]).glob(Path(pref).name + "_t*.jpg"))
    return cand[len(cand) // 2]


tira = "".join(f"<img src='{b64(existe(r))}' style='height:262px;border-radius:4px'>" for r in SESIONES)
FONDOS = {
    "s2": f"<html><body style='margin:0;width:1280px;height:720px;background:#141414;display:flex;justify-content:center;align-items:flex-start;gap:8px;padding-top:160px;box-sizing:border-box'>{tira}</body></html>",
    "s3": f"<html><body style='margin:0;width:1280px;height:720px;background:#141414;display:flex;justify-content:center;padding-top:26px;box-sizing:border-box'><img src='{b64(V/'velocidad.png')}' style='height:520px;background:#fff;padding:14px;border-radius:4px'></body></html>",
    "s6": "<html><body style=\"margin:0;width:1280px;height:720px;background:#000;color:#fff;font-family:'DejaVu Sans',sans-serif;display:flex;flex-direction:column;justify-content:center;padding-left:120px;box-sizing:border-box\">"
          "<div style='font-size:36px;font-weight:bold'>Detección de objetos fuera de la bandeja</div>"
          "<div style='font-size:22px;margin-top:14px;color:#cfcfcf'>Francisco Casasola Calzadilla · Aplicaciones de Soft Computing · Universidad de Sevilla</div>"
          "<div style='font-size:20px;margin-top:8px;color:#9a9a9a'>github.com/Pacocc9/asc-deteccion-objetos</div></body></html>",
}

DUR = {"s1": 10, "s2": 12, "s3": 16, "s4": 10, "s5": 7, "s6": 3}
# fuente de vídeo: (archivo, inicio, recorte o None)
FUENTES = {
    "s1": (VID / "s4_manta_clip01.mov", 0.5, "crop=1080:1400:0:0"),
    "s4": (REPO / "results/alerts/s5_natural_clip06_alertas.mp4", 5.0, None),
    "s5": (REPO / "results/alerts/s5_natural_clip04_alertas.mp4", 11.5, None),
}

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": W, "height": H})
    for k, html in OVERLAYS.items():
        pg.set_content(html)
        pg.wait_for_timeout(150)
        pg.screenshot(path=str(V / f"o_{k}.png"), omit_background=True)
    for k, html in FONDOS.items():
        pg.set_content(html)
        pg.wait_for_timeout(150)
        pg.screenshot(path=str(V / f"f_{k}.png"))
    b.close()

lista = []
for k, d in DUR.items():
    tmp, out = V / f"v2_{k}.tmp.mp4", V / f"v2_{k}.mp4"
    fade = f"fade=in:st=0:d=0.4,fade=out:st={d - 0.4}:d=0.4"
    if k in FUENTES:
        src, t0, crop = FUENTES[k]
        pre = (crop + ",") if crop else ""
        filt = (f"[0:v]trim=start={t0}:duration={d},setpts=PTS-STARTPTS,{pre}fps=30,split[a][b];"
                f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:2,eq=brightness=-0.18[bg];"
                f"[b]scale=-2:{H}[fg];[bg][fg]overlay=(W-w)/2:0[m];"
                f"[1:v]loop=-1:1,trim=duration={d},setpts=PTS-STARTPTS,fps=30[o];"
                f"[m][o]overlay=0:0:shortest=1,{fade},format=yuv420p[v]")
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-framerate", "30", "-i", str(V / f"o_{k}.png"),
               "-filter_complex", filt, "-map", "[v]", "-t", str(d), "-an", *ENC, str(tmp)]
    else:
        entradas = ["-framerate", "30", "-i", str(V / f"f_{k}.png")]
        if k in OVERLAYS:
            entradas += ["-framerate", "30", "-i", str(V / f"o_{k}.png")]
            filt = (f"[0:v]loop=-1:1,trim=duration={d},setpts=PTS-STARTPTS,fps=30[bg];"
                    f"[1:v]loop=-1:1,trim=duration={d},setpts=PTS-STARTPTS,fps=30[o];"
                    f"[bg][o]overlay=0:0,{fade},format=yuv420p[v]")
        else:
            filt = f"[0:v]loop=-1:1,trim=duration={d},setpts=PTS-STARTPTS,fps=30,{fade},format=yuv420p[v]"
        cmd = ["ffmpeg", "-v", "error", "-y", *entradas, "-filter_complex", filt, "-map", "[v]",
               "-t", str(d), *ENC, str(tmp)]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    lista.append(out)

(V / "lista2.txt").write_text("".join(f"file '{p}'\n" for p in lista))
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(V / "lista2.txt"),
                "-c", "copy", "-movflags", "+faststart", str(V / "video_sin_voz_v2.mp4")], check=True)
print("ok")
