import asyncio, pathlib
from playwright.async_api import async_playwright
V = pathlib.Path(__file__).parent
CSS = """
*{margin:0;box-sizing:border-box}
body{width:1920px;height:1080px;background:#f7f6f2;font-family:'Inter',sans-serif;color:#1f1f1f;position:relative;overflow:hidden}
.foot{position:absolute;left:120px;right:120px;bottom:44px;font-size:22px;color:#6b6b6b;display:flex;justify-content:space-between}
h1{font-size:68px;font-weight:700;letter-spacing:-1px;line-height:1.08}
h2{font-size:52px;font-weight:700;letter-spacing:-0.5px;line-height:1.1}
.k{font-size:26px;font-weight:600;color:#6b6b6b;text-transform:uppercase;letter-spacing:2px;margin-bottom:18px}
.big{font-size:40px;line-height:1.35}
.pill{display:inline-block;padding:6px 18px;border-radius:30px;color:#fff;font-weight:600;font-size:32px;margin:6px 8px 6px 0}
.muted{color:#6b6b6b}
.num{font-size:96px;font-weight:800;letter-spacing:-2px;line-height:1}
"""
FOOT = '<div class="foot"><span>Francisco Casasola Calzadilla · Aplicaciones de Soft Computing</span><span>Universidad de Sevilla</span></div>'
SL = {
"A": f"""<img src="hero.jpg" style="position:absolute;left:120px;top:70px;height:880px;border-radius:14px">
<div style="position:absolute;left:900px;top:150px;right:110px">
<div class="k">Detección de objetos en tiempo real</div>
<h1>¿Se ha quedado algo fuera de la bandeja?</h1>
<div class="big" style="margin-top:54px">Avisa de estos tres objetos:</div>
<div style="margin-top:12px"><span class="pill" style="background:#00b894">tijeras</span><span class="pill" style="background:#257de0">destornillador</span><span class="pill" style="background:#f47230">taza</span></div>
<div class="big muted" style="margin-top:40px">y no debe confundirlos con<br>pinzas, cuchillo ni vaso.</div></div>{FOOT}""",
"B": f"""<div style="position:absolute;left:120px;top:80px"><div class="k">Datos propios</div><h2>5 sesiones con luces y fondos distintos</h2></div>
<img src="muestras_etiquetadas.jpg" style="position:absolute;left:120px;top:250px;width:1680px">
<div style="position:absolute;left:120px;right:120px;top:800px;display:flex;gap:90px;align-items:flex-end">
<div><div class="num">30</div><div class="big muted">vídeos</div></div>
<div><div class="num">708</div><div class="big muted">imágenes etiquetadas</div></div>
<div style="flex:1" class="big">Reparto <b>por vídeo</b>.<br>La luz natural (s5), <b>solo en test</b>.</div></div>{FOOT}""",
"C": f"""<div style="position:absolute;left:120px;top:80px"><div class="k">Resultados en test · 3 semillas</div><h2>El YOLO pequeño basta</h2></div>
<img src="velocidad.png" style="position:absolute;left:100px;top:230px;width:1000px">
<div style="position:absolute;left:1180px;top:290px;right:110px">
<div class="big muted">mAP@0,75</div>
<div style="display:flex;gap:50px;margin-top:10px"><div><div class="num" style="color:#f47230">0,90</div><div class="big">YOLO11n</div></div><div><div class="num" style="color:#257de0">0,24</div><div class="big">HOG + SVM</div></div></div>
<div class="big" style="margin-top:60px">Igual de preciso que YOLO11l<br>y <b>7 veces más rápido</b>:<br>14 FPS en un hilo de CPU.</div></div>{FOOT}""",
"D": f"""<div style="position:absolute;left:110px;top:62px;width:664px;height:900px;border-radius:14px;background:#e9e7e1"></div>
<div style="position:absolute;left:880px;top:170px;right:110px">
<div class="k">Regla de alerta con seguimiento</div>
<h2>Avisa si un objeto sigue fuera de la bandeja</h2>
<div style="display:flex;gap:60px;margin-top:70px"><div><div class="num">14<span style="font-size:56px" class="muted"> / 15</span></div><div class="big muted">eventos detectados</div></div>
<div><div class="num">1</div><div class="big muted">falso aviso cada 3 min</div></div></div>
<div class="big muted" style="margin-top:50px">Vídeo de test con luz natural, nunca visto al entrenar.</div></div>{FOOT}""",
"E": f"""<div style="position:absolute;left:110px;top:62px;width:664px;height:900px;border-radius:14px;background:#e9e7e1"></div>
<div style="position:absolute;left:880px;top:220px;right:110px">
<div class="k">Punto débil</div>
<h2>A veces confunde el cuchillo con el destornillador</h2>
<div class="big muted" style="margin-top:50px">Objetos parecidos y objetos sujetos con la mano causan los falsos avisos que quedan.</div></div>{FOOT}""",
}
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width":1920,"height":1080})
        for k, body in SL.items():
            html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
            (V/f"{k}.html").write_text(html, encoding="utf-8")
            await pg.goto((V/f"{k}.html").as_uri()); await pg.wait_for_timeout(300)
            await pg.screenshot(path=str(V/f"{k}.png"))
        await b.close()
asyncio.run(main())
