# Guía de datos, etiquetado y validación local en Chosica

Este documento responde qué entra actualmente al modelo, qué viene de fuera de
Sen12Landslides y cómo construir un conjunto local que permita medir —no sólo mirar—
si la transferencia a Chosica funciona.

## 1. Qué tarea estamos resolviendo realmente

La tarea actual no predice la fecha ni la probabilidad temporal de un huaico. Es una
segmentación espacial: dado un frame **antes** del evento, estima qué píxeles del
terreno son compatibles con una cicatriz/deslizamiento que luego fue observada.

La máscara de Sen12Landslides es estática y se repite en los 15 tiempos. Por eso se
usa como etiqueta histórica, no como una secuencia futura. Los frames posteriores
se usaron sólo en el control diagnóstico: con ellos la tarea se convierte en
detección de una cicatriz ya visible y no es comparable con prevención.

**Implicación:** para Chosica necesitamos, por cada evento, una imagen pre-evento para
la entrada y una evidencia post-evento para construir la máscara. La evidencia
post-evento jamás debe entrar al tensor de predicción.

## 2. Dataset fuente: Sen12Landslides

| Elemento | Qué contiene | Qué usamos |
|---|---|---|
| Cobertura | 13,628 patches en 16 inventarios | Todo el inventario para inventario, negativos y control de dominio |
| Geometría | 128×128 píxeles, 10 m, 1.28×1.28 km | La misma grilla para Chosica |
| Tiempo | 15 frames Sentinel-2 por patch | Un único frame `pre`, seleccionado por fecha y SCL |
| Etiqueta | `MASK` binaria 128×128, estática | `MASK[time=0]` como objetivo espacial |
| Metadatos | evento, fechas, inventario, CRS, `pre_post_dates` | Validamos que `time[pre] < event_date <= time[post]` |
| DEM | Copernicus WorldDEM-30 en grilla de 10 m | Elevación + pendiente con posting real de 30 m |
| Split publicado | S12LS-LD: 4,988 patches anotados | Benchmark de referencia, no suficiente para transferencia |
| Split experimental | `lio`: regiones completas no vistas | Referencia principal para Chosica |

La fuente de verdad de los bugs y decisiones del dataset es
[`decisiones_verificadas_2026-08-13.md`](decisiones_verificadas_2026-08-13.md).
Los datos crudos no están versionados en GitHub; se descargan siguiendo el README.

## 3. Canales exactos que usa la U-Net

### Modelo A: 14 canales espaciales

En este orden exacto:

```text
B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12,
DEM, slope, NDVI, NDMI
```

- B02, B03, B04 y B08 son bandas Sentinel-2 de 10 m.
- B05, B06, B07, B8A, B11 y B12 son bandas de 20 m remuestreadas a la grilla de
  10 m con interpolación suave, no duplicación de píxeles.
- `DEM` es Copernicus GLO-30; la grilla es de 10 m pero el posting efectivo es 30 m.
- `slope` se calcula con la función del proyecto, declarando `dem_posting_m=30`.
- `NDVI = (B08-B04)/(B08+B04)` y `NDMI = (B08-B11)/(B08+B11)`.

Para una etiqueta local compatible no hace falta Sentinel-1 ni una ortofoto de 3 cm:
el modelo actual no los usa. Agregar esos sensores exige reentrenar todos los dominios
y cambiar la arquitectura o el número de canales.

### Modelo B: 20 canales

Agrega, en este orden:

```text
rain24, rain72, rain7d, rain_max_1h,
soil_moisture_0_7, soil_moisture_7_28
```

Son escalares por patch que se expanden a canales constantes de 128×128. No tienen
resolución espacial de 10 m: ERA5 es aproximadamente 25 km y ERA5-Land 9 km. La
expansión sólo permite reutilizar la U-Net.

## 4. Datos extra usados fuera de Sen12Landslides

| Fuente | Uso actual | ¿Entra al modelo? |
|---|---|---|
| Open-Meteo histórico, ERA5/ERA5-Land | `rain24`, `rain72`, `rain7d`, `rain_max_1h`, humedad 0–7 y 7–28 cm | Sí, sólo en Modelo B |
| Sentinel-2 L2A de Earth Search/Element84 | Construir los 100 patches de Chosica | Sí, Modelo A/B |
| Copernicus GLO-30 | DEM y pendiente de Chosica | Sí |
| `RO-MDT-R2.tif` de dron, 0.5 m | Validar DEM y pendiente | No |
| Ortofoto `La Ronda.ecw`, 3 cm | Inspección visual | No |
| GEOCATMIN/INGEMMET | Contraste y candidatos de cicatrices | No: no es ground truth automáticamente |
| Uso de suelo local | Contexto/posible covariable futura | No |
| PeruSAT u otro sensor de alta resolución | Candidato para delinear etiquetas | No, salvo reentrenamiento explícito |

### Qué clima deberíamos agregar para Chosica

Para una primera comparación justa, mantener las seis variables y exactamente las
ventanas del proyecto:

```text
[event_date - 24 h, event_date)
[event_date - 72 h, event_date)
[event_date - 7 d,  event_date)
máximo horario en [event_date - 24 h, event_date)
humedad de suelo 0–7 cm y 7–28 cm antes del evento
```

No usar la lluvia del día del evento ni horas posteriores. Para mejorar Chosica, la
prioridad no es agregar más variables ERA5 sino conseguir lluvia sub-grilla: pluviómetros
locales, radar o un producto satelital validado con estaciones. Si se cambia la fuente,
crear una variante B-local y no mezclar silenciosamente sus estadísticas con B-ERA5.

## 5. Cómo crear etiquetas de Chosica

### 5.1 Unidad mínima de registro

Cada fila representa un patch de 128×128 a 10 m y debe incluir:

1. `event_id` estable: evento + quebrada/sector, no un identificador por patch.
2. `event_date`: fecha del disparo o una fecha de intervalo con incertidumbre explícita.
3. `pre_image_id` y `pre_image_date`, con `pre_image_date < event_date`.
4. `post_image_id` y `post_image_date`, con `event_date <= post_image_date`.
5. `mask_path`: `.npy` binario `(128,128)` en la grilla UTM EPSG:32718.
6. `label_source`, versión, anotador y `confidence` en `[0,1]`.
7. `split`, resolución, CRS y dimensiones.

El esquema está en [`data/reference/chosica_manifest.example.csv`](../data/reference/chosica_manifest.example.csv).

### 5.2 Flujo de etiquetado recomendado

1. **Inventario de eventos:** reunir GEOCATMIN, informes técnicos, municipalidad,
   imágenes post-evento y reportes de quebradas. Registrar fuente y fecha; no asumir
   que cada punto de GEOCATMIN es una cicatriz rasterizable.
2. **Confirmación visual:** para cada candidato, comparar un frame Sentinel-2
   pre-evento y uno post-evento sin nubes. PeruSAT/ortofoto puede ayudar a dibujar el
   borde, pero debe conservarse la fuente y la fecha de la imagen.
3. **Delineación:** dibujar el polígono de la cicatriz/deposito visible en la imagen
   post-evento; rasterizarlo a la grilla exacta de 10 m, sin suavizar la máscara.
4. **Revisión:** un segundo anotador revisa una muestra; resolver desacuerdos y guardar
   una versión de la máscara. Las áreas ambiguas pueden ser `uncertain` y quedar fuera
   de train/val/test.
5. **Patches positivos:** extraer ventanas que contengan la cicatriz, conservando
   también contexto de ladera y quebrada.
6. **Patches negativos controlados:** para el mismo evento y ventana climática,
   seleccionar quebradas/sectores cercanos donde la imagen post-evento confirme que no
   hubo cicatriz. No usar un día soleado sin lluvia: produciría negativos fáciles y
   haría que el clima separase la clase por una razón artificial.
7. **Metadatos climáticos:** generar una fila por patch con las seis variables, la
   celda climática y la fuente. Patches del mismo evento/celda pueden compartir clima;
   eso se registra, no se cuenta como evidencia independiente.
8. **Control de fuga:** un mismo `event_id`, quebrada y bloque espacial deben quedar en
   un solo split. Nunca dividir patches vecinos del mismo evento aleatoriamente.

### 5.3 Cuántas etiquetas hacen falta

| Cantidad y diversidad | Qué permite afirmar |
|---|---|
| <25 patches o un solo evento | Sólo prueba técnica y calibración exploratoria |
| 25–50 patches, varios eventos | Fine-tuning inicial; usar AP como señal principal |
| 50–100 patches, ≥4–5 eventos/quebradas | Holdout local razonable y comparación A/B |
| 100+ patches, varios años y cuencas | Reentrenamiento mixto con evaluación local más estable |

Los 50 patches equivalen a unos 81.9 km² de área de patch, pero el número solo no
garantiza diversidad: 50 ventanas del mismo huaico siguen siendo una sola evidencia.

## 6. Cómo incorporarlos sin contaminar el experimento

No sobreescribir Sen12Landslides ni mezclar máscaras locales en `data/reference/`.
Mantener un conjunto versionado aparte:

```text
data/chosica/                  # ignorado por Git; datos locales
  manifest.csv
  climate.csv
  images_pre/                  # 14 canales espaciales o fuentes para construirlos
  masks/*.npy                   # 128x128, uint8, 0/1
  provenance/                   # imágenes, fuentes y decisiones de anotación
  splits.json                   # separación por evento/quebrada
```

El orden de incorporación recomendado es:

1. **Baseline congelado:** correr el modelo `lio/A_sin_clima` sin actualizar pesos;
   sólo aplicar la normalización regional calculada con imágenes Chosica no etiquetadas.
2. **Fine-tuning local:** empezar con 25–50 patches, conservar la arquitectura y los
   14 canales, usar augmentations geométricas sincronizadas y seleccionar época por
   `AP` en un holdout de eventos. No elegir el umbral sobre el test.
3. **Ablación local:** comparar A-sin-clima y B-ERA5 con los mismos patches, splits,
   semillas y presupuesto. Si se agrega lluvia sub-grilla, compararla como B-local
   separada.
4. **Reentrenamiento mixto:** sólo con 100+ patches diversos; mezclar batches de
   Sen12Landslides y Chosica o ponderar Chosica, pero recalcular `norm` usando sólo el
   train mixto y repetir `lio` para no perder transferencia global.
5. **Modelo Chosica-específico:** si la prioridad pasa a ser sólo Chosica, entrenar
   con sus eventos y dejar un test por año/quebrada totalmente oculto.

## 7. Validación: cómo saber si funciona

### Particiones

La unidad independiente es el evento, no el píxel. Una partición mínima es:

- train: eventos de algunas quebradas/años;
- val: eventos y, si es posible, quebradas distintas;
- test: eventos y quebradas nunca vistos.

El ejemplo de [`chosica_splits.example.json`](../data/reference/chosica_splits.example.json)
ilustra la regla. `scripts/16_validate_chosica_labels.py` rechaza manifests donde un
`event_id` aparece en varios splits, fechas imposibles, máscaras no binarias o tamaños
incompatibles.

### Métricas y controles

Reportar, siempre por evento y luego agregado:

- **AP/PR-AUC:** métrica principal, independiente del umbral;
- IoU, F1, precision y recall con umbral fijado usando sólo validation;
- baseline trivial de todo positivo y baseline de elevación/pendiente;
- intervalo bootstrap por evento, nunca bootstrap de píxeles como si fueran muestras;
- porcentaje de nubes, desfase geométrico y acuerdo entre anotadores;
- distribución de predicciones y calibración; para uso operativo, curva de falsas
  alarmas por quebrada.

El resultado mínimo que justificaría continuar es AP del test local por encima del
baseline y superior al modelo congelado, repetido con varias semillas y sin que la
mejora desaparezca al ocultar eventos completos. Si sólo mejora F1 después de cambiar
el umbral, mejoró calibración, no necesariamente la representación.

## 8. Criterio de decisión

| Resultado del holdout local | Decisión |
|---|---|
| AP no supera baseline o cae al ocultar eventos | No publicar mapa; conseguir mejores etiquetas o cambiar entrada |
| Normalización mejora, fine-tuning no | Usar sólo susceptibilidad relativa y recolectar más eventos |
| Fine-tuning con 25–50 mejora AP en varios eventos | Continuar etiquetado y repetir con 3+ semillas |
| Reentrenamiento mixto mejora Chosica pero empeora `lio` | Mantener modelos global y local separados |
| Modelo B-ERA5 no mejora A | No vender el clima como señal; priorizar lluvia local sub-grilla |
| B-local mejora AP de forma repetida | Integrar lluvia local, documentar fuente y recalcular todo |

La hipótesis es razonable, pero **todavía no está validada en Chosica** porque faltan
etiquetas locales independientes. Este protocolo convierte esa incertidumbre en un
experimento falsable.
