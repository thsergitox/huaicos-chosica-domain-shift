# Documento técnico — Predicción multimodal de susceptibilidad a huaicos mediante Deep Learning

> ⚠️ **ACTUALIZADO 2026-08-13.** Tras inspeccionar el dataset real, tres afirmaciones de
> este documento resultaron falsas y el diseño experimental del §17 resultó no
> interpretable. Las correcciones están marcadas en línea como **[CORRECCIÓN 2026-08-13]**.
> El registro completo de qué se verificó, con qué método, y qué se decidió está en
> [`decisiones_verificadas_2026-08-13.md`](./decisiones_verificadas_2026-08-13.md), que
> **manda sobre este documento** donde haya conflicto.

> **Fuentes base del proyecto:**  
> Dataset: [Sen12Landslides — Hugging Face](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)  
> Paper: [Höhn et al. (2025), *A Spatio-Temporal Dataset for Satellite-Based Landslide Detection*](https://doi.org/10.1038/s41597-025-06167-2)  
> Código oficial: [PaulH97/Sen12Landslides — GitHub](https://github.com/PaulH97/Sen12Landslides)

## 1. Nombre provisional

**Predicción espacial de susceptibilidad a huaicos mediante aprendizaje profundo multimodal y transferencia a Chosica**

## 2. Pregunta de investigación

**¿La incorporación de condiciones climáticas previas a un evento mejora la capacidad de una red neuronal convolucional para identificar, píxel a píxel, zonas susceptibles a deslizamientos inducidos por lluvia?**

## 3. Hipótesis

Una red neuronal que combine información espectral, características topográficas, índices de vegetación/humedad y variables climáticas antecedentes podría identificar mejor zonas susceptibles que una red entrenada únicamente con información espectral y topográfica.

Compararemos **exactamente dos configuraciones**:

### Modelo A — Baseline espacial
Sentinel-2 + DEM + pendiente + NDVI + NDMI.

### Modelo B — Modelo propuesto
Todo lo anterior + variables climáticas previas al evento.

La pregunta experimental es:

> **¿Agregar contexto climático mejora la segmentación espacial?**

---

# 4. Dataset principal

Utilizaremos [**Sen12Landslides**](https://huggingface.co/datasets/paulhoehn/Sen12Landslides), específicamente la tarea **S12LS-LD** con Sentinel-2. El [paper de Scientific Data](https://doi.org/10.1038/s41597-025-06167-2) describe el conjunto como multimodal y multitemporal, con imágenes Sentinel-1/Sentinel-2, DEM, anotaciones a nivel de píxel y fechas de evento.

El [README oficial](https://github.com/PaulH97/Sen12Landslides) reporta para S12LS-LD:

- **4,988 patches Sentinel-2 anotados**;
- tamaño de patch **128 × 128 píxeles**;
- resolución armonizada de **10 m**;
- **15 pasos temporales**;
- 10 bandas Sentinel-2;
- DEM;
- máscara binaria de deslizamiento;
- metadatos de fecha, ubicación y pares pre/post.

Fuentes:
- [Dataset en Hugging Face](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)
- [Paper](https://doi.org/10.1038/s41597-025-06167-2)
- [Repositorio oficial](https://github.com/PaulH97/Sen12Landslides)

## 4.1 Formato de una muestra

Los archivos están en formato **NetCDF (`.nc`)**. Según el [repositorio oficial](https://github.com/PaulH97/Sen12Landslides), un patch Sentinel-2 puede contener:

- B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12;
- SCL;
- DEM;
- MASK;
- `event_date`;
- `pre_post_dates`;
- información espacial/CRS.

---

# 5. Reformulación que propone nuestro proyecto

Sen12Landslides fue publicado principalmente para **detección y análisis espacio-temporal de deslizamientos**, no como un sistema de pronóstico de huaicos. Esto está explicitado en el [paper](https://doi.org/10.1038/s41597-025-06167-2).

Nuestra propuesta experimental es diferente:

**información disponible antes del evento → condiciones ambientales previas → máscara asociada al evento**

La intención es evitar utilizar deliberadamente imágenes posteriores donde la cicatriz del deslizamiento ya sea visible.

> **Nota metodológica:** antes de entrenar, verificaremos por patch cómo está codificada la `MASK` en relación con `event_date` y `pre_post_dates`. No asumiremos que cualquier frame puede utilizarse como etiqueta futura sin comprobar la estructura real del archivo.

> **[CORRECCIÓN 2026-08-13] — verificación hecha, resultado: la `MASK` es ESTÁTICA.**
> Abriendo `chimanimani_s2_1002.nc`: `MASK` tiene forma `(15, 128, 128)` pero los 15 pasos
> son idénticos (89 píxeles positivos en cada uno). Es el mismo polígono replicado; el
> loader oficial hace `isel(time=0)`. `DEM` también es constante en el tiempo
> (`np.all(dem == dem[0]) == True`).
>
> Consecuencia: **la fuga temporal no puede entrar por la máscara**, porque la etiqueta es
> un atributo estático del patch, no un estado futuro. Sólo puede entrar por (a) los frames
> de entrada que elijamos y (b) la ventana climática. Ambos se controlan explícitamente
> (ver §10 corregido).

---

# 6. Variable objetivo

La salida será una matriz de **128 × 128**.

- `0`: píxel fuera de la zona anotada.
- `1`: píxel dentro de la zona anotada como deslizamiento.

La U-Net producirá un valor continuo:

**P(deslizamiento) ∈ [0,1]**

por píxel.

Esto se interpretará como **susceptibilidad/probabilidad estimada por el modelo**, no como intensidad física del huaico.

---

# 7. Construcción del dataset enriquecido

## 7.1 Bandas espectrales Sentinel-2

El dataset Sen12Landslides utiliza 10 bandas Sentinel-2. La documentación de la colección oficial de Sentinel-2 Surface Reflectance en Google Earth Engine está aquí:

[**COPERNICUS/S2_SR_HARMONIZED — Google Earth Engine**](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)

Canales utilizados:

1. B02 — Azul.
2. B03 — Verde.
3. B04 — Rojo.
4. B05 — Red Edge.
5. B06 — Red Edge.
6. B07 — Red Edge.
7. B08 — NIR.
8. B8A — Red Edge.
9. B11 — SWIR.
10. B12 — SWIR.

**Fuente de las bandas de Sen12:** [Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)  
**Referencia de Sentinel-2:** [Google Earth Engine Data Catalog](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)

---

# 7.2 Topografía

11. **DEM — Digital Elevation Model / Modelo Digital de Elevación.**

El DEM ya forma parte de Sen12Landslides según el [dataset oficial](https://huggingface.co/datasets/paulhoehn/Sen12Landslides) y el [paper](https://doi.org/10.1038/s41597-025-06167-2).

12. **Pendiente.**

La pendiente se derivará del DEM mediante procesamiento raster.

> **[CORRECCIÓN 2026-08-13] — el DEM no tiene 10 m, y derivar la pendiente a 10 m la corrompe.**
> El DEM de Sen12Landslides es **Copernicus WorldDEM-30 replicado por vecino más cercano**
> a la grilla de Sentinel-2: medido sobre 34 patches, el 63 % de los pares adyacentes en
> `x` y el 70 % en `y` son idénticos (bloque de ~3 px). El gradiente a 10 m sobre esa
> escalera daba **bandas de hasta 60°** en el canal de pendiente.
>
> El operador se eligió midiendo contra una rampa analítica de 20° replicada 3×, no por
> intuición: `np.gradient` a 30 m —la corrección "obvia"— introduce un sesgo de **−13°**.
> El adoptado es promediado por bloque de 3 px más gradiente en la grilla nativa, con
> sesgo **+0.01°**. En datos reales la pendiente máxima baja de 63.9° a 47.3° y el
> bandeado se reduce 3.5×. Ver `decisiones_verificadas_2026-08-13.md` §3.4.

Total acumulado: **12 canales espaciales**.

---

# 7.3 Índices derivados

## NDVI

**Normalized Difference Vegetation Index — Índice de Vegetación de Diferencia Normalizada.**

`NDVI = (B08 - B04) / (B08 + B04)`

Las bandas B08 y B04 están disponibles tanto en Sen12Landslides como en [Sentinel-2 Surface Reflectance de Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED).

## NDMI

**Normalized Difference Moisture Index — Índice de Humedad de Diferencia Normalizada.**

`NDMI = (B08 - B11) / (B08 + B11)`

B08 y B11 también forman parte de [Sentinel-2](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED).

Total acumulado:

**14 canales espaciales.**

---

# 7.4 Variables climáticas agregadas con Google Earth Engine

Usaremos las coordenadas y la fecha del evento de cada patch de [Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides) para cruzarlo con productos climáticos globales.

## GPM-IMERG

Fuente oficial en Earth Engine:

[**NASA/GPM_L3/IMERG_V07 — GPM IMERG Release 07**](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)

La colección dispone de estimaciones de precipitación con **cadencia de 30 minutos** y cobertura global.

Variables propuestas:

15. **Rain24** — precipitación acumulada en las 24 h previas.

16. **Rain72** — precipitación acumulada en las 72 h previas.

17. **Rain7d** — precipitación acumulada durante los siete días previos.

18. **RainMax30** — máxima intensidad de precipitación de 30 minutos dentro de la ventana previa.

**Fuente:** [GPM IMERG V07 en Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)

> **[CORRECCIÓN 2026-08-13] — la fuente primaria pasa a ser Open-Meteo (ERA5), no IMERG.**
> Google Earth Engine exige registrar un proyecto de Google Cloud desde el navegador
> (acción humana no automatizable) y no había credenciales en la máquina. Para no bloquear
> el proyecto se usa el [archivo histórico de Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api),
> derivado de ERA5, sin credenciales. Probado contra la API real en la ventana del ciclón
> Idai: **604.8 mm en 9 días, máx 29.6 mm/h** — físicamente consistente.
>
> `Rain24`, `Rain72` y `Rain7d` se calculan igual. **`RainMax30` se sustituye por
> `RainMax1h`**, porque la cadencia de 30 minutos es exclusiva de IMERG. Si la
> autenticación de GEE llega a tiempo, IMERG se enchufa produciendo el mismo
> `climate_features.csv` y `RainMax30` vuelve.

---

# 7.5 Estado hidrológico

Utilizaremos [**ERA5-Land Hourly**](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY), un reanálisis terrestre global disponible en Earth Engine con variables de suelo, precipitación, runoff y otras condiciones terrestres.

Variables propuestas:

19. **SoilMoisture** — humedad del suelo.

20. **Runoff24** — escorrentía superficial acumulada durante las últimas 24 h.

**Fuente:** [ERA5-Land Hourly — Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

> **[CORRECCIÓN 2026-08-13] — `Runoff24` se sustituye por `SoilMoisture_7_28cm`.**
> `SoilMoisture` sí está disponible vía Open-Meteo con `models=era5_land`
> (`soil_moisture_0_to_7cm`, verificado: 0.49 m³/m³ de suelo saturado durante Idai). Pero
> `runoff` devuelve 216/216 NaN en todas las combinaciones probadas: Open-Meteo no lo
> expone. Se reemplaza por la humedad de suelo de la capa 7–28 cm, que es también un
> descriptor de estado hidrológico antecedente. El Modelo B mantiene sus **20 canales**.
> Con GEE, `Runoff24` real vuelve a estar disponible.

---

# 8. Dataset final

## Modelo A — Sin clima

- 10 bandas Sentinel-2;
- DEM;
- pendiente;
- NDVI;
- NDMI.

**14 canales.**

Dimensión aproximada:

`14 × 128 × 128`

## Modelo B — Con clima

- los 14 canales anteriores;
- Rain24;
- Rain72;
- Rain7d;
- RainMax30 → **RainMax1h** *[CORRECCIÓN 2026-08-13]*;
- SoilMoisture (0–7 cm);
- Runoff24 → **SoilMoisture_7_28cm** *[CORRECCIÓN 2026-08-13]*.

**20 canales.**

Dimensión aproximada:

`20 × 128 × 128`

Salida:

`1 × 128 × 128`

---

# 9. Cómo incorporar el clima como “bandas”

[IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07) y [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY) poseen una resolución espacial mucho más gruesa que Sentinel-2. Por ello, no afirmaremos que disponemos de precipitación real a 10 m.

Para el MVP utilizaremos una estrategia simple:

1. extraer el valor climático correspondiente a la ubicación del patch y la ventana temporal;
2. normalizarlo;
3. expandir ese valor como canal 128×128.

Ejemplo:

`Rain24 = 38.2 mm`

La banda puede quedar constante en todo el patch si este cae dentro de una sola celda climática.

Esto funciona como **contexto global del patch**.

### Mejora futura

Una arquitectura multimodal más rigurosa podría separar:

- rama CNN para información espacial;
- rama MLP/temporal para clima;
- fusión de embeddings.

Para el Winter Camp priorizamos la versión de bandas extra por simplicidad y trazabilidad.

---

# 10. Prevención de fuga temporal

No utilizaremos variables meteorológicas posteriores al evento.

Si el evento ocurre en el día **D**, el pipeline utilizará únicamente información disponible antes del evento. Como Sen12Landslides incluye `event_date` y `pre_post_dates`, la selección temporal se puede construir a partir de dichos metadatos.  
Fuente: [Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)

Ejemplos conceptuales:

- Rain24: ventana previa a D;
- Rain72: 72 horas anteriores;
- Rain7d: siete días anteriores.

Cuando la hora exacta del evento no sea confiable, adoptaremos una regla conservadora que evite incluir horas posteriores.

> **[CORRECCIÓN 2026-08-13] — dos trampas en los metadatos que había que resolver antes.**
>
> **1. `center_lat` y `center_lon` NO son latitud y longitud.** En
> `chimanimani_s2_1002.nc`: `center_lat: 7790720.0`, `center_lon: 480640.0`,
> `crs: EPSG:32736`. Son coordenadas **proyectadas UTM** — `center_lat` es un *northing*.
> Consultar el clima con esos valores como lat/lon manda la petición al Golfo de Guinea.
> Se usan en cambio las coordenadas de `patch_locations.geojson` del repo oficial, que ya
> están en WGS84; para patches fuera de `S12LS-LD` se reproyecta con `pyproj` leyendo el
> `crs` del propio archivo. Validación: el centro reproyectado da 32.815 °E, 19.980 °S y su
> `event_date` (2019-03-15) coincide con el landfall del ciclón Idai.
>
> **2. `pre_post_dates` son ÍNDICES, no conteos.** Para el mismo patch,
> `pre_post_dates = {'pre': 8, 'post': 9}` con `time[8] = 2019-03-10` (anterior al evento) y
> `time[9] = 2019-03-20` (posterior). Es decir: `pre` = índice del último frame pre-evento,
> `post` = índice del primer frame post-evento. Leído como conteo, el frame 8 —que **es**
> pre-evento— se descartaría o se trataría como posterior. Esta interpretación se valida
> sobre los 4,988 patches comprobando `time[pre] < event_date <= time[post]`.
>
> **3. El frame pre-evento no se elige a ciegas.** Verificado en `chimanimani_s2_1000`: la
> media de B04 por paso temporal es `[611, 617, 642, 652, 545, 455, 375, 390, 381, 362,
> 2620, 413, …]` — el índice 10 es una nube. Se selecciona el frame pre-evento **menos
> nublado** usando `SCL`, que además contiene el valor 255 como *nodata* y hay que tratarlo
> explícitamente.

---

# 11. Modelo principal — U-Net 2D

El modelo principal será una **U-Net 2D**, una arquitectura encoder-decoder diseñada para segmentación con conexiones de salto entre niveles.

Paper original:

[**Ronneberger, Fischer & Brox (2015) — U-Net: Convolutional Networks for Biomedical Image Segmentation**](https://arxiv.org/abs/1505.04597)

La elegimos porque nuestra tarea necesita una **salida espacial píxel a píxel**, no solo una etiqueta global.

Sen12Landslides evalúa arquitecturas espacio-temporales más complejas como U-ConvLSTM, 3D U-Net y U-TAE; sus benchmarks están disponibles en el [paper](https://doi.org/10.1038/s41597-025-06167-2) y [repositorio oficial](https://github.com/PaulH97/Sen12Landslides). Para el MVP elegimos una U-Net 2D más pequeña por tiempo y hardware.

---

# 12. Arquitectura U-Net propuesta

Entrada Modelo B:

`20 × 128 × 128`

Encoder:

- bloque 1: 32 filtros;
- bloque 2: 64 filtros;
- bloque 3: 128 filtros;
- bloque 4: 256 filtros.

Bottleneck:

- 512 filtros.

Decoder:

- 256;
- 128;
- 64;
- 32.

Salida:

- 1 canal.

Cada bloque:

- Conv 3×3;
- BatchNorm;
- ReLU;
- Conv 3×3;
- BatchNorm;
- ReLU.

Downsampling:

`MaxPool 2×2`

Upsampling:

`ConvTranspose 2×2`

Salida:

`logit → sigmoid → probabilidad`

> Estos hiperparámetros son **decisiones de nuestro prototipo**, no valores reportados por el paper de Sen12Landslides.

---

# 13. Hiperparámetros iniciales U-Net

| Parámetro | Valor inicial |
|---|---:|
| Resolución | 128×128 |
| Batch size | 8 |
| Épocas máximas | 40 |
| Optimizador | AdamW |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Dropout encoder | 0.10 |
| Dropout bottleneck | 0.20 |
| Early stopping | 7 épocas |
| Gradient clipping | 1.0 |
| Precisión | FP16 / Mixed Precision |
| Seed | 42 |

Si una GPU de 6 GB produce **OOM (Out Of Memory)**:

`batch_size = 4`

Los parámetros son una configuración inicial de ingeniería y deberán ajustarse con validación.

---

# 14. Función de pérdida

El [repositorio de Sen12Landslides](https://github.com/PaulH97/Sen12Landslides) advierte un fuerte desbalance de clase, con la clase de deslizamiento ocupando una fracción pequeña de los píxeles.

Por ello proponemos:

`Loss = 0.5 × Weighted BCE + 0.5 × Dice Loss`

### BCE
**Binary Cross Entropy.**

### Dice Loss
Penaliza la falta de superposición espacial entre máscara real y predicha.

La ponderación 0.5/0.5 es una decisión inicial del prototipo.

---

# 15. Normalización

### Sentinel-2
Normalización por banda usando estadísticas del conjunto de entrenamiento.

El repositorio oficial de Sen12Landslides proporciona archivos `norm.json` para sus splits y una versión armonizada de los datos:  
[Repositorio Sen12Landslides](https://github.com/PaulH97/Sen12Landslides)

### DEM y pendiente
Z-score.

### NDVI / NDMI
Conservar su escala física y, si es necesario, normalizar usando train.

### Variables climáticas
Z-score calculado únicamente sobre train.

Nunca calcularemos estadísticas usando test.

---

# 16. Data augmentation

Transformaciones propuestas:

- flip horizontal: `p=0.5`;
- flip vertical: `p=0.5`;
- rotaciones de 90°, 180° o 270°.

No aplicaremos cambios arbitrarios de color porque las bandas espectrales tienen significado físico.

El paper original de U-Net utiliza data augmentation como componente importante del entrenamiento:  
[U-Net paper](https://arxiv.org/abs/1505.04597)

---

# 17. Diseño experimental

Entrenaremos dos modelos:

## A — espacial
Sin variables climáticas.

## B — multimodal
Con variables climáticas.

Mantendremos:

- mismo split;
- misma arquitectura;
- misma seed;
- mismos hiperparámetros.

Así hacemos un **estudio de ablación** donde la diferencia principal es el clima.

### Interpretación

- `B > A`: el clima aporta señal útil.
- `B ≈ A`: el clima añadido no aporta mejora clara.
- `B < A`: la estrategia de incorporación puede estar introduciendo ruido o requerir otra arquitectura.

---

> ## ⚠️ [CORRECCIÓN 2026-08-13] — este diseño, tal como estaba, NO podía responder la pregunta
>
> ### La evidencia
>
> Contado sobre el `splits.json` oficial de `S12LS-LD`:
>
> ```
> pixel_annotated:  min 50   max 8911   patches con 0 positivos: 0
> fracción positiva media: 620.7 / 16384 = 3.79 %
> inventarios: 13  (italy 1802 | kyrgyzstan1 701 | newzealand 535 | chimanimani 349 | ...)
> train ∩ test comparten inventario: SÍ
> ```
>
> **El 100 % de los patches son positivos** y provienen de **13 eventos**.
>
> ### Los dos modos de falla
>
> **1. El clima no puede discriminar dentro del patch.** El §9 expande cada variable
> climática como canal **constante** 128×128. Si todos los patches tuvieron evento, un canal
> constante no aporta información para decidir *qué píxel* se deslizó — que es la tarea.
> Predicción teórica: `B ≈ A`, casi por construcción.
>
> **2. El clima es un identificador de región disfrazado.** Con 13 eventos, las 6 variables
> climáticas toman esencialmente 13 combinaciones: funcionan como un one-hot del inventario.
> Y como los splits oficiales reparten al azar **dentro** de cada inventario, el test
> comparte región con el train. Si sale `B > A`, la causa más probable es **memorización de
> región, no señal física**.
>
> Los tres resultados del cuadro de interpretación quedaban, entonces, ininterpretables.
> No era un defecto de implementación: era del diseño.
>
> ### El diseño corregido — tres protocolos, no uno
>
> | # | Protocolo | Qué responde |
> |---|---|---|
> | 1 | **Split oficial** `S12LS-LD` (3192/798/998) | Referencia comparable con el benchmark publicado. Se reporta como *in-region*. |
> | 2 | **Leave-inventory-out**: train en ~10 inventarios, val en 1–2, test en 2–3 **nunca vistos** | Mata el modo de falla 2 — el clima no puede memorizar una región que no vio. Es además el **proxy directo de la transferencia a Chosica** del §21. |
> | 3 | **Incorporar los patches NO anotados** del set completo de S2 (13,628 patches, 50.6 % sin anotar) | Mata el modo de falla 1 — introduce varianza de etiqueta **a nivel patch**, así el clima recupera poder discriminativo real: ¿llovió y hubo evento, vs. llovió y no hubo? Costo de descarga: **cero**, están en los mismos `.tar.gz`. |
>
> Se entrenan **4 corridas**: A y B × (protocolo 1, protocolo 2).
>
> **La conclusión sobre el aporte del clima se saca del protocolo 2.** El protocolo 1 se
> reporta sólo por comparabilidad con el benchmark, y su resultado va acompañado del caveat
> de autocorrelación espacial train/test.

---

# 18. Métricas

El [benchmark de Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides) reporta métricas como Precision, Recall, F1, IoU y AP para la clase de deslizamiento debido al desbalance.

## IoU
**Intersection over Union — Intersección sobre Unión.**

Mide la superposición entre máscara predicha y real.

## Precision
De todo lo marcado como positivo, cuánto era realmente positivo.

## Recall
De todos los positivos reales, cuántos detectamos.

## F1 / Dice
Equilibra Precision y Recall y mide similitud de máscaras.

## PR-AUC
**Area Under the Precision-Recall Curve.**

Útil para evaluar clases positivas raras.

## AP
**Average Precision.**

Es otra forma común de resumir la curva Precision–Recall, también usada en el benchmark oficial de Sen12Landslides.

### No usar Accuracy como métrica principal

Con un porcentaje pequeño de píxeles positivos, predecir casi todo como negativo puede producir una Accuracy aparentemente alta sin resolver el problema. El propio [repositorio de Sen12Landslides](https://github.com/PaulH97/Sen12Landslides) recomienda mirar métricas binarias sobre la clase de deslizamiento.

---

# 19. Umbral

La red genera probabilidades.

El umbral de decisión no se fijará obligatoriamente en 0.5.

Se seleccionará usando **solo validación**, optimizando una métrica definida previamente, por ejemplo F1 o IoU.

---

# 20. Modelo tabular opcional — XGBoost

Si el tiempo lo permite, compararemos con un modelo tabular basado en XGBoost.

Paper base:

[**Chen & Guestrin (2016) — XGBoost: A Scalable Tree Boosting System**](https://doi.org/10.1145/2939672.2939785)

Una fila podría contener:

- elevación;
- pendiente;
- NDVI;
- NDMI;
- Rain24;
- Rain72;
- SoilMoisture;
- Runoff24;
- clase/target.

Hiperparámetros iniciales:

```yaml
n_estimators: 500
max_depth: 6
learning_rate: 0.05
subsample: 0.8
colsample_bytree: 0.8
min_child_weight: 5
reg_alpha: 0.1
reg_lambda: 1.0
objective: binary:logistic
eval_metric: aucpr
tree_method: hist
early_stopping_rounds: 50
```

Estos parámetros son **una configuración inicial nuestra**, no los hiperparámetros del paper de XGBoost.

---

# 21. Transferencia a Chosica

Para mantener compatibilidad con entrenamiento, la primera inferencia sobre Chosica utilizará imágenes [Sentinel-2 Surface Reflectance](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) con las mismas bandas de entrada.

El clima global podrá obtenerse inicialmente con:

- [GPM IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07);
- [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY).

En la etapa peruana se podrá contrastar/enriquecer con información de SENAMHI:

- [PISCO / indicadores basados en PISCO — SENAMHI](https://www.senamhi.gob.pe/?p=sequias);
- [Descarga de datos hidrometeorológicos — SENAMHI](https://www.senamhi.gob.pe/?p=descarga-datos-hidrometeorologicos).

PISCO es un producto interpolado de información climatológica/hidrológica nacional descrito por SENAMHI en sus plataformas oficiales: [fuente SENAMHI](https://www.senamhi.gob.pe/?p=sequias).

La información del ANA proporcionada por el equipo se integrará una vez que se definan exactamente sus variables, temporalidad, resolución y formato.

---

# 22. Datos locales de alta resolución

El equipo dispone de información local descrita en sus archivos de trabajo:

- ortofoto RGB de dron de aproximadamente 3 cm/píxel;
- pendiente;
- topografía;
- litología;
- suelo;
- informes técnicos;
- peligros geológicos;
- zonas críticas;
- uso de suelo;
- coeficientes de Manning.

Estos datos son **fuente interna del proyecto / GEOCATMIN y levantamiento local**, no provienen de Sen12Landslides.

Como referencia institucional para información geodinámica en Perú puede consultarse:

- [IGP — Zonifica Perú](https://zonificaperu.igp.gob.pe/)
- [IGP — análisis histórico de precipitaciones en Chosica y Chaclacayo](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)

No ingresaremos directamente una ortofoto de 3 cm en una CNN entrenada con Sentinel-2 a 10 m sin un proceso explícito de adaptación de resolución/dominio.

---

# 23. Limitaciones

1. Sen12Landslides es un dataset de **landslides**, no un catálogo exclusivo de huaicos peruanos.  
   Fuente: [paper](https://doi.org/10.1038/s41597-025-06167-2).

2. El clima agregado mediante [IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07) y [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY) tiene resolución mucho más gruesa que Sentinel-2.

3. Nuestro modelo principal estima **susceptibilidad espacial**, no intensidad física.

4. Una alerta operativa futura requeriría pronóstico meteorológico y validación institucional.

5. La transferencia global → Chosica debe evaluarse; no se asumirá que generaliza automáticamente.

> **[CORRECCIÓN 2026-08-13] — limitaciones adicionales, con los números correctos.**
>
> 6. **El clima es contexto escalar, no un campo espacial.** Un patch de 128 px son
>    **1.28 km de lado**, y cae íntegro dentro de una sola celda en los tres productos
>    climáticos: ERA5 ~25 km (lluvia), ERA5-Land ~9 km (humedad), IMERG ~11 km. Frente a los
>    10 m de Sentinel-2. La expansión a canal 128×128 del §9 es una conveniencia para que
>    entre por la misma U-Net, **no** una pretensión de resolución.
>
> 7. **Sólo hay 13 eventos.** Por más que haya 4,988 patches, el número de combinaciones
>    climáticas independientes es del orden de 13. La potencia estadística para detectar el
>    aporte del clima está limitada por los eventos, no por los patches.
>
> 8. **Los splits oficiales no separan por inventario**, así que el protocolo 1 tiene
>    autocorrelación espacial entre train y test.
>
> 9. **La comparación con el benchmark publicado no es de igual a igual.** Los baselines
>    (ConvGRU 0.59 F1, U-ConvLSTM 0.63 F1, Unet3D 0.59, U-TAE 0.55) son modelos
>    **espacio-temporales** entrenados 100 épocas con 3 semillas. Nuestra U-Net 2D
>    mono-frame con 15–40 épocas va a quedar por debajo. El objetivo del proyecto es la
>    **comparación controlada A vs B**, no batir el benchmark.

---

# 24. Glosario

**CNN:** Convolutional Neural Network / Red Neuronal Convolucional.

**U-Net:** arquitectura encoder-decoder para segmentación. [Paper original](https://arxiv.org/abs/1505.04597)

**DEM:** Digital Elevation Model / Modelo Digital de Elevación.

**RGB:** Red, Green, Blue.

**NIR:** Near Infrared / Infrarrojo cercano.

**SWIR:** Short-Wave Infrared / Infrarrojo de onda corta.

**NDVI:** Normalized Difference Vegetation Index.

**NDMI:** Normalized Difference Moisture Index.

**GPM:** Global Precipitation Measurement. [IMERG en Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)

**IMERG:** Integrated Multi-satellitE Retrievals for GPM. [Fuente](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)

**ERA5-Land:** reanálisis terrestre de ECMWF/Copernicus. [Fuente](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

**IoU:** Intersection over Union.

**F1:** media armónica de Precision y Recall.

**PR-AUC:** Area Under the Precision-Recall Curve.

**AP:** Average Precision.

**BCE:** Binary Cross Entropy.

**FP16:** precisión numérica de 16 bits.

**OOM:** Out Of Memory.

**CRS:** Coordinate Reference System.

**WGS84:** sistema geográfico de referencia ampliamente utilizado.

**Runoff:** escorrentía.

**Ablation Study:** comparación controlada para medir el aporte de un componente.

---

# 25. Arquitectura resumida

```text
S12LS-LD
      │
      ├── Sentinel-2 pre-evento
      │       ├── 10 bandas
      │       ├── NDVI
      │       └── NDMI
      │
      ├── DEM
      │       └── pendiente
      │
      └── event_date + ubicación
              │
              ▼
      GOOGLE EARTH ENGINE
              │
        ┌─────┴─────────┐
        │               │
      IMERG         ERA5-Land
        │               │
     lluvia         humedad/runoff
        └──────┬────────┘
               │
               ▼
        tensor 20 canales
               │
             U-NET
               │
               ▼
   probabilidad por píxel
               │
               ▼
           CHOSICA
```

---

# 26. Referencias principales

1. Höhn, P. et al. (2025). *A Spatio-Temporal Dataset for Satellite-Based Landslide Detection*. Scientific Data.  
   https://doi.org/10.1038/s41597-025-06167-2

2. Sen12Landslides — dataset oficial.  
   https://huggingface.co/datasets/paulhoehn/Sen12Landslides

3. Sen12Landslides — código y configuraciones.  
   https://github.com/PaulH97/Sen12Landslides

4. Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*.  
   https://arxiv.org/abs/1505.04597

5. Google Earth Engine — Sentinel-2 SR Harmonized.  
   https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED

6. Google Earth Engine — NASA GPM IMERG V07.  
   https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07

7. Google Earth Engine — ERA5-Land Hourly.  
   https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY

8. Chen, T., Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*.  
   https://doi.org/10.1145/2939672.2939785

9. SENAMHI — PISCO / información climática.  
   https://www.senamhi.gob.pe/?p=sequias

10. IGP — precipitaciones históricas y huaicos en Chosica/Chaclacayo.  
    https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111
