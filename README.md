# Detección de objetos fuera de la bandeja (ASC, Pista B)

Proyecto final de Aplicaciones de Soft Computing (Bloque I, Machine Learning), Ingeniería del Software, Universidad de Sevilla.
Autor: Francisco Casasola Calzadilla.

El sistema detecta en tiempo real **tijeras, destornillador y taza** y avisa cuando uno de ellos se queda **fuera de la bandeja**.
Los objetos parecidos **pinzas, cuchillo y vaso** aparecen en escena pero no se etiquetan: el detector tiene que ignorarlos.

- Informe: [`report/main.tex`](report/main.tex) (LaTeX, en español).
- Vídeo de 1 minuto: [`video/video_final.mp4`](video/video_final.mp4).

## Resultados en test

Media ± desviación de 3 semillas. FPS medidos en CPU con 1 hilo (AMD Ryzen 7 7730U), imagen a imagen.

| Modelo | mAP@0,75 | mAP@0,5 | mAP@0,5:0,95 | FPS (CPU) |
|---|---|---|---|---|
| HOG + SVM (ajustado en valid) | 0,236 ± 0,004 | 0,473 | 0,255 | 0,38 |
| YOLO11n | 0,896 ± 0,007 | 0,955 | 0,835 | 14,1 |
| YOLO11l | 0,897 ± 0,017 | 0,951 | 0,831 | 2,0 |

Diferencias de mAP@0,75 con intervalo bootstrap pareado al 95 % (remuestreo de los 10 clips de test):

| Comparación | Diferencia | IC 95 % |
|---|---|---|
| YOLO11n − HOG+SVM | +0,659 | [+0,577; +0,714] |
| YOLO11l − HOG+SVM | +0,661 | [+0,589; +0,711] |
| YOLO11l − YOLO11n | +0,001 | [−0,021; +0,023] |

YOLO11n es el modelo elegido: misma precisión que YOLO11l y siete veces más rápido.

**Alerta** (YOLO11n + ByteTrack, aviso tras 5 fotogramas seguidos fuera, unos 0,33 s, confianza ≥ 0,6; parámetros elegidos en valid):
14 de 15 eventos de test detectados, 3 falsos avisos en 9 minutos (0,33 por minuto) y 0,22 s de retraso mediano.

Las cifras exactas están en `results/comparacion_test.json`, `results/metricas_extra_test.json` y `results/alerts/evaluacion.json`.

## Datos

30 vídeos grabados con un iPhone 13 (1080p, 30 fps), en 5 sesiones de 6 clips con luces y fondos distintos, con cámara cenital sobre un suelo de baldosa naranja.

| Sesión | Luz | Fondo |
|---|---|---|
| s1 | luz fuerte de habitación | baldosa |
| s2_lampara | lámpara | baldosa |
| s3_tenue | luz tenue y alejada | baldosa |
| s4_manta | luz fuerte de habitación | manta gris lisa |
| s5_natural | luz natural | baldosa |

**Reparto por vídeo, nunca por fotograma.** Todos los fotogramas de un vídeo van al mismo reparto, para que no haya fuga de datos:

- `train`: clips 1–4 de s1–s4 (382 imágenes)
- `valid`: clip 5 de s1–s4 (86 imágenes)
- `test`: clip 6 de s1–s4 y los 6 clips de s5, una luz que el modelo no ve al entrenar (240 imágenes)

Etiquetado en Roboflow (formato YOLOv8): 95 imágenes a mano y el resto pre-etiquetadas con Auto Label y revisadas.
Comprobaciones de calidad: 30 imágenes etiquetadas otra vez desde cero (94,8 % de cajas coinciden con IoU ≥ 0,75) y una auditoría con el modelo (`data/label_audit_review.csv`).

Los vídeos y las imágenes **no están en el repositorio** (privacidad y tamaño); sí están las etiquetas (`dataset/labels/`) y todos los CSV con la información de cada clip y fotograma.

## Estructura

```
config/crops.json            ventana de recorte por sesión
config/trays.json            contorno de la bandeja por clip (para la alerta)
data/sessions.csv            los 30 clips con sesión, luz, fondo y reparto
data/frames_manifest.csv     las 708 imágenes del dataset
data/alert_events.csv        eventos de referencia anotados a mano (ver data/ALERTAS_README.md)
dataset/                     etiquetas YOLO exportadas de Roboflow
notebooks/yolo_colab.ipynb   entrenamiento y evaluación de YOLO11n y YOLO11l en Colab (GPU T4)
scripts/                     todo el código (ver abajo)
results/                     métricas, ajuste del baseline, curvas de entrenamiento y alerta
report/                      informe en LaTeX, bibliografía y figuras
video/                       vídeo final, guion y script de montaje
```

## Cómo reproducirlo

Requisitos: Python 3.10 o superior, ffmpeg en el PATH y
`pip install numpy opencv-python==4.11.0.86 scikit-learn joblib matplotlib ultralytics lap`.
Los comandos se lanzan desde la raíz del repositorio.

1. **Fotogramas** (necesita los vídeos originales):
   ```
   python scripts/process_videos.py preview --videos-dir RUTA_VIDEOS
   python scripts/process_videos.py frames  --videos-dir RUTA_VIDEOS
   ```
2. **Baseline HOG + SVM** (para cada semilla 0, 1 y 2):
   ```
   python scripts/tune_hog_svm.py --frames frames
   python scripts/baseline_hog_svm.py train   --frames frames --seed 0
   python scripts/baseline_hog_svm.py predict --frames frames --seed 0 --split test
   ```
3. **YOLO11n y YOLO11l**: abrir `notebooks/yolo_colab.ipynb` en Colab con GPU. Entrena 50 épocas por modelo y semilla, y guarda pesos y predicciones.
   La velocidad en CPU se mide en local:
   ```
   python scripts/speed_yolo.py --pesos RUTA/best.pt --nombre yolo11n_seed0 --frames frames
   ```
4. **Comparación, bootstrap y figuras**:
   ```
   python scripts/compare_models.py
   python scripts/analysis_figures.py --frames frames
   python scripts/make_figures.py --frames frames
   ```
5. **Alerta**:
   ```
   python scripts/alert.py detect   --videos-dir RUTA_VIDEOS --pesos RUTA/yolo11n_best.pt
   python scripts/alert.py evaluate
   python scripts/alert.py render   --videos-dir RUTA_VIDEOS --clip s5_natural_clip06
   ```
6. **Calidad de las etiquetas** (opcional): `make_relabel_sample.py`, `compare_labels.py` y `audit_labels.py`.

Cada script explica sus opciones al principio del archivo y con `--help`.

## Uso de herramientas de IA

El código, los análisis y el borrador del informe se hicieron con ayuda de Claude (Anthropic), y el pre-etiquetado con Roboflow Auto Label.
El detalle de qué se hizo con cada herramienta y cómo se comprobó está en el anexo C del informe.
