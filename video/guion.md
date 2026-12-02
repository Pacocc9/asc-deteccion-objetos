# Guion del vídeo (58 s)

| Tiempo | Pantalla | Narración |
|---|---|---|
| 0–10 s | Título y objetos | Este sistema avisa cuando unas tijeras, un destornillador o una taza se quedan fuera de la bandeja, sin confundirlos con objetos parecidos como unas pinzas, un cuchillo o un vaso. |
| 10–22 s | Dataset | Grabé treinta vídeos en cinco sesiones con luces y fondos distintos, y saqué setecientas ocho imágenes etiquetadas. Las repartí por vídeo, y la sesión con luz natural la reservé solo para el test. |
| 22–38 s | Resultados | Comparé un método clásico, HOG con SVM, con dos YOLO, uno pequeño y uno grande, con tres semillas cada uno. El YOLO pequeño consigue un mAP de 0,90 frente al 0,24 del clásico, y va siete veces más rápido que el grande sin perder precisión. |
| 38–48 s | Demo de la alerta | Con seguimiento entre fotogramas, la alerta detecta catorce de quince eventos, con un falso aviso cada tres minutos. |
| 48–55 s | Falso aviso | Su punto débil: aquí avisa de un destornillador fuera, pero en realidad es el cuchillo. |
| 55–58 s | Cierre | (silencio) |

Grabada por Francisco el 2 de diciembre; el vídeo final es `video_final.mp4`.

`build_video.py` genera el vídeo sin voz (rutas del entorno donde se montó; necesita playwright y ffmpeg).
