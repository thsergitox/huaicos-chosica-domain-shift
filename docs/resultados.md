# Resultados de la ablación

> Generado por `scripts/08_report.py` desde `data/results/*.csv`.
> Métricas **binarias sobre la clase de deslizamiento**, umbral elegido en
> validación maximizando F1. Una sola semilla (42): son resultados **preliminares**.

## Cómo leer el objetivo del proyecto

El objetivo de esta tabla es una **ablación controlada**: comparar el mismo modelo y
los mismos datos con 14 canales espaciales (Modelo A) frente a los mismos 14 más seis
variables climáticas antecedentes (Modelo B). No significa que hayamos abandonado la
predicción. Significa que primero medimos si el clima agrega señal sin cambiar a la vez
la arquitectura, el split o el presupuesto de entrenamiento.

La entrada es un frame Sentinel-2 **anterior** al evento. La `MASK` es la etiqueta
histórica de la cicatriz observada en ese patch; en Sen12Landslides es estática y se
repite en los 15 tiempos. Las imágenes posteriores sólo se usan para el control
diagnóstico o para justificar una etiqueta, nunca como entrada del modelo preventivo.

## No usamos dos datasets fusionados

Sen12Landslides es el dataset supervisado base. Open-Meteo/ERA5/ERA5-Land es una tabla
climática unida por fecha y coordenada; no es un segundo dataset de imágenes. Landslide4Sense
no se mezcló ni se hizo matching con Sen12Landslides: sólo se consultó como referencia
de benchmark para contextualizar métricas de detección post-evento.

## U-Net 2D frente a U-Net 3D

La U-Net 2D recibe `(canales, 128, 128)` y permite aislar la pregunta preventiva con
un único frame pre-evento. Una U-Net 3D o ConvGRU recibe una secuencia temporal y puede
aprender cambios entre frames, pero los benchmarks publicados usan una tarea de
detección espacio-temporal en la que aparecen frames post-evento. Podríamos entrenar
una variante 3D, pero para que fuera preventiva tendríamos que restringirla a frames
anteriores, rediseñar la entrada y repetir el experimento; no sería comparable con el
benchmark publicado sin esa aclaración.

## Métricas en test

| Protocolo | Modelo | Canales | IoU | F1 | Precision | Recall | AP | Época |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Split oficial (comparte las 13 regiones) | A sin clima | 14 | 0.1013 | 0.1839 | 0.1477 | 0.2436 | 0.1145 | 58 |
| Split oficial (comparte las 13 regiones) | B con clima | 20 | 0.1062 | 0.1921 | 0.1528 | 0.2584 | 0.1181 | 57 |
| Región no vista (contaminado: 63 % sismos en val) | A sin clima | 14 | 0.0236 | 0.0462 | 0.0624 | 0.0366 | 0.0649 | 12 |
| Región no vista (contaminado: 63 % sismos en val) | B con clima | 20 | 0.0716 | 0.1337 | 0.0919 | 0.2448 | 0.0784 | 35 |
| Región no vista + negativos emparejados | A sin clima | 14 | 0.0103 | 0.0204 | 0.0442 | 0.0133 | 0.0553 | 11 |
| Región no vista + negativos emparejados | B con clima | 20 | 0.0070 | 0.0140 | 0.0554 | 0.0080 | 0.0722 | 4 |
| Región no vista, SÓLO eventos por lluvia (limpio) | A sin clima | 14 | 0.0199 | 0.0391 | 0.0206 | 0.3846 | 0.0201 | 23 |
| Región no vista, SÓLO eventos por lluvia (limpio) | B con clima | 20 | 0.0320 | 0.0620 | 0.0337 | 0.3903 | 0.0285 | 25 |

## Contra el baseline trivial (predecir todos los píxeles como positivos)

Sin esta referencia, un F1 de 0.18 y uno de 0.05 parecen los dos malos; en
realidad uno está 3× sobre el baseline y el otro por debajo.

| Protocolo | % píxeles positivos | Baseline F1 | Modelo F1 | ×base | Baseline AP | Modelo AP | ×base |
|---|---:|---:|---:|---:|---:|---:|---:|
| Split oficial (comparte las 13 regiones) — A sin clima | 3.06% | 0.0594 | 0.1839 | **3.10×** | 0.0306 | 0.1145 | **3.74×** |
| Split oficial (comparte las 13 regiones) — B con clima | 3.06% | 0.0594 | 0.1921 | **3.24×** | 0.0306 | 0.1181 | **3.86×** |
| Región no vista (contaminado: 63 % sismos en val) — A sin clima | 5.09% | 0.0969 | 0.0462 | **0.48×** | 0.0509 | 0.0649 | **1.27×** |
| Región no vista (contaminado: 63 % sismos en val) — B con clima | 5.09% | 0.0969 | 0.1337 | **1.38×** | 0.0509 | 0.0784 | **1.54×** |
| Región no vista + negativos emparejados — A sin clima | 2.33% | 0.0456 | 0.0204 | **0.45×** | 0.0233 | 0.0553 | **2.37×** |
| Región no vista + negativos emparejados — B con clima | 2.33% | 0.0456 | 0.0140 | **0.31×** | 0.0233 | 0.0722 | **3.09×** |
| Región no vista, SÓLO eventos por lluvia (limpio) — A sin clima | 1.74% | 0.0343 | 0.0391 | **1.14×** | 0.0174 | 0.0201 | **1.15×** |
| Región no vista, SÓLO eventos por lluvia (limpio) — B con clima | 1.74% | 0.0343 | 0.0620 | **1.81×** | 0.0174 | 0.0285 | **1.64×** |

## Aporte del clima (B − A)

**AP es la única métrica independiente del umbral.** F1 e IoU dependen del umbral,
que se elige en validación, así que un Δ F1 grande con Δ AP chico significa mejor
calibración y no mejor discriminación.

| Protocolo | AP: A → B | Δ AP **relativo** | Δ F1 | umbral A → B | Lectura |
|---|:-:|---:|---:|:-:|---|
| Split oficial (comparte las 13 regiones) | 0.1145 → 0.1181 | **+3.2 %** | +0.0082 | 0.54 → 0.64 | **B ≈ A** |
| Región no vista (contaminado: 63 % sismos en val) | 0.0649 → 0.0784 | **+20.9 %** | +0.0875 | 0.50 → 0.22 | **B > A** ; el Δ F1 relativo supera por mucho al de AP → **buena parte es calibración** |
| Región no vista + negativos emparejados | 0.0553 → 0.0722 | **+30.8 %** | -0.0064 | 0.62 → 0.71 | **B > A** |
| Región no vista, SÓLO eventos por lluvia (limpio) | 0.0201 → 0.0285 | **+42.2 %** | +0.0229 | 0.26 → 0.04 | **B > A** |

## Contexto: benchmark publicado en la tarjeta del dataset

| Modelo | Precision | Recall | F1 | IoU | AP |
|---|---:|---:|---:|---:|---:|
| ConvGRU | 0.53 | 0.67 | 0.59 | 0.42 | 0.61 |
| U-TAE | 0.41 | 0.86 | 0.55 | 0.38 | 0.69 |
| Unet3D | 0.52 | 0.68 | 0.59 | 0.42 | 0.63 |
| U-ConvLSTM | 0.55 | 0.73 | 0.63 | 0.46 | 0.67 |

**No es una comparación de igual a igual** y hay que decirlo: esos son modelos
**espacio-temporales** que usan los 15 pasos, entrenados 100 épocas con 3 semillas
y evaluados promediando semillas. Acá hay una U-Net **2D mono-frame**, 60 épocas y
una semilla. El objetivo del proyecto es la ablación controlada A vs B, no batir
el benchmark.

## Corridas que no llegaron a plateau

- `official/A_sin_clima`: mejor época **58** de 60 corridas — **no llegó a plateau**, el número es un piso.
