# Detección de objetos en tiempo real (ASC, Pista B)

Proyecto final de Aplicaciones de Soft Computing (Bloque I, Machine Learning), Ingeniería del Software, Universidad de Sevilla.

**Propósito:** avisar cuando un objeto queda fuera de la bandeja.

**Clases a detectar (3):** tijeras, destornillador, taza.
**Objetos parecidos que NO se etiquetan:** pinzas, cuchillo, vaso. Además hay distractores en algunos clips: llave, bolígrafo, ficha de póker.

## Datos

30 vídeos grabados con un iPhone 13 (1080p, 30 fps): 5 sesiones de 6 clips, con luces y fondos distintos.

| Sesión | Luz | Fondo | Orientación |
|---|---|---|---|
| s1 | luz fuerte de habitación | baldosa | vertical |
| s2_lampara | lámpara | — | horizontal |
| s3_tenue | luz tenue y alejada | — | vertical |
| s4_manta | luz fuerte de habitación | manta gris lisa en el suelo | vertical |
| s5_natural | luz natural | — | vertical |

Los vídeos **no están en el repositorio** (privacidad y tamaño). Los nombres finales están en `data/sessions.csv`.

### Regla crítica: reparto por vídeo, nunca por fotograma

Todos los fotogramas de un vídeo van al mismo reparto, para evitar fuga de datos.

- `train`: clips 1–4 de las sesiones s1–s4
- `valid`: clip 5 de las sesiones s1–s4
- `test`: clip 6 de las sesiones s1–s4 y los 6 clips de s5 (una luz que el modelo no ve al entrenar)

## Estructura

```
config/crops.json          ventana de recorte por sesión
data/sessions.csv          los 30 clips con sesión, luz, fondo y reparto
data/exclude_ranges.csv    tramos descartados (por ejemplo, si sale una persona)
data/frames_manifest.csv   fotogramas generados (lo crea el script)
scripts/process_videos.py  recorta y extrae fotogramas
```

## Cómo ejecutarlo (Windows)

1. Instala ffmpeg: `winget install Gyan.FFmpeg` y abre una terminal nueva.
2. Clona el repo y entra: `git clone https://github.com/Pacocc9/asc-deteccion-objetos.git`
3. Comprueba los recortes (crea `previews/` con el recuadro en rojo):
   `python scripts/process_videos.py preview --videos-dir "C:\ruta\a\tus\videos"`
4. Cuenta los fotogramas sin escribir nada:
   `python scripts/process_videos.py frames --videos-dir "C:\ruta\a\tus\videos" --dry-run`
5. Extrae los fotogramas (crea `frames/train`, `frames/valid`, `frames/test`):
   `python scripts/process_videos.py frames --videos-dir "C:\ruta\a\tus\videos"`

El recorte quita una franja del borde con elementos que no deben aparecer en el dataset. Hay que aplicarlo **antes** de subir nada a Roboflow.

## Pasos siguientes

Etiquetado en Roboflow, baseline HOG+SVM, YOLO pequeño y grande (3 semillas cada uno), mAP@0.75, FPS, intervalo bootstrap pareado, regla de aviso con seguimiento entre fotogramas, informe en LaTeX y vídeo de 1 minuto.
