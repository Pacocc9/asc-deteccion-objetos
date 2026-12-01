import base64, subprocess, os, shutil
from pathlib import Path
from playwright.sync_api import sync_playwright

V = Path(__file__).resolve().parent
REPO = Path("/home/claude/asc-deteccion-objetos")
FR = Path("/home/claude/work/frames")
W, H = 1280, 720


def b64(p):
    ext = "png" if str(p).endswith(".png") else "jpeg"
    return f"data:image/{ext};base64," + base64.b64encode(Path(p).read_bytes()).decode()


CSS = """
*{margin:0;padding:0;box-sizing:border-box}
body{width:1280px;height:720px;background:#f6f3ee;color:#1f1f1f;font-family:'DejaVu Sans',sans-serif;overflow:hidden;position:relative}
.kicker{font-size:18px;letter-spacing:3px;text-transform:uppercase;color:#b3262e;font-weight:bold}
h1{font-size:46px;line-height:1.12;margin-top:10px;font-weight:bold}
h2{font-size:34px;font-weight:bold}
.sub{font-size:22px;color:#4a4a4a;margin-top:16px;line-height:1.4}
.chip{display:inline-block;font-size:21px;padding:8px 16px;border-radius:22px;margin:6px 6px 0 0}
.on{background:#b3262e;color:#fff}
.off{border:2px solid #9a9a9a;color:#5c5c5c}
.lab{font-size:16px;color:#5c5c5c;letter-spacing:2px;text-transform:uppercase;margin-top:28px}
.foot{position:absolute;left:60px;bottom:28px;font-size:15px;color:#6b6b6b}
"""


def page(body):
    return f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"


SLIDES = {
"s1": page(f"""
<img src="{b64(FR/'train/s4_manta_clip01_t000.90.jpg')}" style="position:absolute;left:60px;top:36px;height:600px;border-radius:10px">
<div style="position:absolute;left:600px;top:120px;width:620px">
  <div class="kicker">Detección en tiempo real</div>
  <h1>¿Se ha quedado algo fuera de la bandeja?</h1>
  <div class="lab">Detecta</div>
  <span class="chip on">tijeras</span><span class="chip on">destornillador</span><span class="chip on">taza</span>
  <div class="lab">Ignora, aunque se parezcan</div>
  <span class="chip off">pinzas</span><span class="chip off">cuchillo</span><span class="chip off">vaso</span>
</div>
<div class="foot">Francisco Casasola Calzadilla · Aplicaciones de Soft Computing · Universidad de Sevilla</div>
"""),
"s2": page(f"""
<div style="position:absolute;left:60px;top:40px"><div class="kicker">Datos</div><h2 style="margin-top:8px">Un dataset grabado y etiquetado a mano</h2></div>
<img src="{b64(V/'muestras_etiquetadas.jpg')}" style="position:absolute;left:60px;top:140px;width:1160px">
<div style="position:absolute;left:60px;top:500px;width:1160px;display:flex;gap:18px">
  {''.join(f'<div style="flex:1;background:#fff;border-radius:10px;padding:16px 18px"><div style="font-size:38px;font-weight:bold;color:#b3262e">{n}</div><div style="font-size:18px;color:#4a4a4a;margin-top:4px">{t}</div></div>' for n,t in [("30","vídeos en 5 sesiones"),("708","imágenes etiquetadas"),("3","clases + 3 objetos parecidos"),("1","sesión (luz natural) solo para test")])}
</div>
<div class="foot">Reparto por vídeo, nunca por fotograma: ningún vídeo aparece a la vez en entrenamiento y en test.</div>
"""),
"s3": page(f"""
<div style="position:absolute;left:60px;top:40px"><div class="kicker">Resultados en test</div><h2 style="margin-top:8px">Clásico frente a YOLO</h2></div>
<div style="position:absolute;left:60px;top:170px;width:1160px;display:flex;gap:24px">
  {''.join(f'<div style="flex:1;background:{bg};color:{fg};border-radius:14px;padding:28px 28px"><div style="font-size:26px;font-weight:bold">{m}</div><div style="font-size:16px;opacity:.8;margin-top:22px;letter-spacing:2px">mAP@0,75</div><div style="font-size:84px;font-weight:bold;line-height:1">{a}</div><div style="font-size:16px;opacity:.8;margin-top:26px;letter-spacing:2px">VELOCIDAD</div><div style="font-size:40px;font-weight:bold">{f} FPS</div></div>' for m,a,f,bg,fg in [("HOG + SVM","0,24","0,4","#ffffff","#1f1f1f"),("YOLO11n · pequeño","0,90","14","#b3262e","#ffffff"),("YOLO11l · grande","0,90","2","#ffffff","#1f1f1f")])}
</div>
<div style="position:absolute;left:60px;top:560px;font-size:22px;color:#4a4a4a;width:1160px">El pequeño iguala al grande en precisión y va <b style="color:#1f1f1f">7 veces más rápido</b>. Ventaja sobre el clásico: +0,66 (IC 95 % de +0,58 a +0,71).</div>
<div class="foot">Media de 3 semillas · FPS en CPU, 1 hilo (AMD Ryzen 7 7730U); en una GPU T4 YOLO11n supera los 100 FPS.</div>
"""),
"s4": page("""
<div style="position:absolute;left:640px;top:150px;width:580px">
  <div class="kicker">La alerta en acción</div>
  <h1>Seguimiento entre fotogramas + aviso tras 0,33 s fuera</h1>
  <div style="margin-top:34px;font-size:26px;line-height:1.7">
    <div><b style="color:#b3262e;font-size:34px">14 de 15</b> eventos detectados</div>
    <div><b style="color:#b3262e;font-size:34px">1</b> falso aviso cada 3 minutos</div>
    <div><b style="color:#b3262e;font-size:34px">0,2 s</b> de retraso mediano</div>
  </div>
</div>
<div class="foot">Vídeo de test con luz natural, nunca visto al entrenar. Blanco: bandeja · rojo: objeto fuera.</div>
"""),
"s5": page("""
<div style="position:absolute;left:640px;top:180px;width:580px">
  <div class="kicker">Punto débil</div>
  <h1>El cuchillo, fuera de la bandeja, se toma por un destornillador</h1>
  <div class="sub">Es la causa de 36 de sus 66 falsas detecciones. Siguiente paso: más ejemplos de cuchillos y bolígrafos como negativos.</div>
</div>
"""),
"s6": page("""
<div style="position:absolute;left:0;top:0;width:1280px;height:720px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center">
  <div class="kicker">Proyecto final · Pista B</div>
  <h1 style="max-width:1000px">Detección de objetos fuera de la bandeja con un dataset propio</h1>
  <div class="sub">Francisco Casasola Calzadilla · Universidad de Sevilla</div>
  <div class="sub" style="font-size:20px">github.com/Pacocc9/asc-deteccion-objetos</div>
</div>
"""),
}

DUR = {"s1": 10, "s2": 12, "s3": 16, "s4": 10, "s5": 7, "s6": 3}
CLIPS = {"s4": ("s5_natural_clip06", 5.0), "s5": ("s5_natural_clip04", 11.5)}
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30"]

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": W, "height": H})
    for k, html in SLIDES.items():
        pg.set_content(html)
        pg.wait_for_timeout(200)
        pg.screenshot(path=str(V / f"{k}.png"))
    b.close()

lista = []
for k, d in DUR.items():
    tmp, out = V / f"scene_{k}.tmp.mp4", V / f"scene_{k}.mp4"
    fade = f"fade=in:st=0:d=0.35:color=0xf6f3ee,fade=out:st={d-0.35}:d=0.35:color=0xf6f3ee"
    if k in CLIPS:
        clip, t0 = CLIPS[k]
        src = REPO / "results" / "alerts" / f"{clip}_alertas.mp4"
        filt = (f"[1:v]trim=start={t0}:duration={d},setpts=PTS-STARTPTS,fps=30,scale=-2:600[c];"
                f"[0:v]loop=-1:1,trim=duration={d},setpts=PTS-STARTPTS,fps=30[bg];"
                f"[bg][c]overlay=x=110:y=36:shortest=1,{fade},format=yuv420p[v]")
        cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(V / f"{k}.png"), "-i", str(src),
               "-filter_complex", filt, "-map", "[v]", "-t", str(d), *ENC, str(tmp)]
    else:
        cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(V / f"{k}.png"),
               "-vf", f"format=yuv420p,loop=-1:1,trim=duration={d},{fade}", *ENC, str(tmp)]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    lista.append(out)

(V / "lista.txt").write_text("".join(f"file '{p}'\n" for p in lista))
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(V / "lista.txt"),
                "-c", "copy", "-movflags", "+faststart", str(V / "video_sin_voz.mp4")], check=True)
print("ok")
