# Vídeo de 1 minuto

`video_final.mp4` es el vídeo entregado: 58 s, 1280x720 a 30 fps, con la narración grabada por Francisco.

- `build_video.py` monta el vídeo sin voz: 6 escenas (10, 12, 16, 10, 7 y 3 s) con fondos e imágenes propios,
  rótulos sencillos dibujados con Playwright y fundidos de 0,4 s. Las escenas de la alerta usan los vídeos de
  `python scripts/alert.py render` (s5_natural_clip06 desde 5 s y s5_natural_clip04 desde 11,5 s).
  Las escenas se codifican por separado (H.264, CRF 20) y se unen con el demuxer concat y `-c copy`.
- La voz (grabada con el móvil viendo el vídeo) se añade con `-c:v copy`: se quita el medio segundo inicial
  de silencio y se aplica un filtro paso alto de 80 Hz, una reducción de ruido suave (`afftdn`) y `loudnorm` a -16 LUFS.
- `slides.py` es la primera versión de las diapositivas, que se descartó.
- El guion de la narración está en `guion.md`.
