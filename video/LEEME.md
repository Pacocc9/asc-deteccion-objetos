# Vídeo de 1 minuto

- `slides.py` dibuja las 5 diapositivas (1920x1080) con Playwright a partir de `hero.jpg`,
  `muestras_etiquetadas.jpg` (de report/figures) y `velocidad.png` (report/figures/velocidad_precision.pdf a 300 ppp).
- Las escenas D y E superponen los vídeos de `python scripts/alert.py render`
  (s5_natural_clip06 de 6 a 16 s y s5_natural_clip04 de 11,5 a 18,5 s), escalados a 644x880 en (120, 72).
- Duraciones: A 12 s, B 13 s, C 16 s, D 10 s, E 7 s (58 s), a 30 fps, H.264 CRF 18, con fundidos de 0,4 s;
  se unen con el demuxer concat y `-c copy`, y la voz se añade con `-c:v copy`.

Guion de la narración (por escenas):

1. (0-12 s) Este sistema avisa cuando unas tijeras, un destornillador o una taza se quedan fuera de la bandeja, sin confundirlos con objetos parecidos como unas pinzas, un cuchillo o un vaso.
2. (12-25 s) Grabé treinta vídeos en cinco sesiones con luces y fondos distintos, y saqué setecientas ocho imágenes etiquetadas. Las repartí por vídeo, y la sesión con luz natural la reservé solo para el test.
3. (25-41 s) Comparé un método clásico, HOG con SVM, con dos YOLO, uno pequeño y uno grande, con tres semillas cada uno. El YOLO pequeño consigue un mAP de 0,90 frente al 0,24 del clásico, y va siete veces más rápido que el grande sin perder precisión.
4. (41-51 s) Con seguimiento entre fotogramas, la alerta detecta catorce de quince eventos, con un falso aviso cada tres minutos.
5. (51-58 s) Su punto débil: a veces confunde el cuchillo con el destornillador.
