# Cómo anotar los eventos de alerta

Un **evento** es: una tijera, un destornillador o una taza queda **suelto fuera de la bandeja**
(nadie lo sujeta) durante **al menos 1 segundo**.

- `inicio_s`: segundo del vídeo en que lo sueltas fuera de la bandeja.
- `fin_s`: segundo en que lo vuelves a coger (o el final del vídeo si sigue fuera).
- `objeto`: tijeras, destornillador o taza.
- Si un objeto ya está fuera al empezar el vídeo, `inicio_s` = 0.
- Los objetos parecidos (pinzas, cuchillo, vaso, llave, bolígrafo, ficha) no cuentan.
- Un objeto que solo pasa por fuera en la mano no es un evento.
- Un objeto **fuera del plano** (que la cámara no ve) no es un evento: solo cuenta lo que se ve en la imagen. Meterlo desde fuera del plano directamente a la bandeja no es un evento. Si lo dejas en el suelo dentro de la imagen y fuera de la bandeja 1 s o más, sí.
- Si un objeto suelto fuera de la bandeja sale del plano, `fin_s` es el segundo en que deja de verse.
- Si mueves un objeto de un sitio a otro **sin volver a la bandeja** y lo tienes en la mano menos de 2 s, es **un solo evento**: desde que lo sueltas la primera vez hasta que lo recoges del todo. Si vuelve a la bandeja entre medias, o lo sostienes en la mano 2 s o más, son dos eventos.
- Objeto **a medias** sobre el borde: cuenta como fuera solo si **su punto central** (la mitad del objeto) está fuera de la bandeja. Con el 40 % dentro y el 60 % fuera, es un evento; con la mitad o más dentro, no lo es. Si no lo tienes claro, anótalo igualmente y escribe `borde` en la columna `nota`.
- Si un clip no tiene ningún evento, escribe una fila con `objeto` vacío y nota `sin eventos`.
- Basta con precisión de medio segundo.

Clips a anotar (14):

| clip | reparto | duración (s) |
|---|---|---|
| s1_clip05 | valid | 27.6 |
| s2_lampara_clip05 | valid | 54.3 |
| s3_tenue_clip05 | valid | 46.6 |
| s4_manta_clip05 | valid | 41.1 |
| s1_clip06 | test | 55.1 |
| s2_lampara_clip06 | test | 58.5 |
| s3_tenue_clip06 | test | 43.2 |
| s4_manta_clip06 | test | 49.3 |
| s5_natural_clip01 | test | 40.8 |
| s5_natural_clip02 | test | 51.8 |
| s5_natural_clip03 | test | 79.0 |
| s5_natural_clip04 | test | 47.5 |
| s5_natural_clip05 | test | 58.3 |
| s5_natural_clip06 | test | 54.1 |

Ejemplo de filas:

```
clip,reparto,objeto,inicio_s,fin_s,nota
s1_clip06,test,taza,0,12.5,ya estaba fuera al empezar
s1_clip06,test,tijeras,20.0,31.5,
s4_manta_clip05,valid,,,,sin eventos
```

Los clips de **valid** se usan para ajustar la regla (cuántos fotogramas seguidos hacen falta para avisar);
los de **test** solo para medirla al final.
