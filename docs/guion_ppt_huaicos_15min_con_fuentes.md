# Documento para PPT — Storytelling y guion de 15 minutos

> ⚠️ **ACTUALIZADO 2026-08-13.** Este guion se escribió antes de inspeccionar los datos.
> Varias afirmaciones resultaron falsas y el pipeline climático cambió de fuente. Las
> correcciones están marcadas **[CORRECCIÓN 2026-08-13]**. El registro completo está en
> [`decisiones_verificadas_2026-08-13.md`](./decisiones_verificadas_2026-08-13.md).
>
> **Lo más importante que cambió para la narrativa:** el experimento ya no es una sola
> comparación A vs B, son **dos protocolos**. Y el resultado con más peso científico no es
> "el clima mejora el modelo", sino **cuánto se cae el rendimiento al pasar a una región
> nunca vista** — que es exactamente la pregunta de Chosica. Ver la nueva Diapositiva 8b.

> Objetivo: una exposición de **12:30–13:30 min**, dejando margen dentro de los 15 minutos.

## Fuentes principales para la narrativa

- [El Niño Costero 2017 — SENAMHI / IDESEP](https://idesep.senamhi.gob.pe/portalidesep/idesep_tema_evento_el_nino_la_nina_nino_2017.jsp)
- [Chosica y precipitaciones históricas — IGP](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)
- [CENDEHUA — IGP](https://www.gob.pe/41855-centro-de-monitoreo-de-deslizamientos-y-huaicos-cendehua)
- [Sen12Landslides — dataset](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)
- [Sen12Landslides — paper](https://doi.org/10.1038/s41597-025-06167-2)
- [GPM IMERG — Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)
- [ERA5-Land — Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)
- [U-Net — paper original](https://arxiv.org/abs/1505.04597)

---

# Diapositiva 1 — Cuando la costa deja de ser desierto

**Tiempo: 40 s**

## Visual

- imagen potente de huaico/inundación en la costa peruana;
- mapa simple del Perú con costa resaltada.

## Texto mínimo

### Cuando la costa deja de ser desierto

**El Niño → lluvias extremas → activación de quebradas → huaicos**

## Guion

“Durante episodios de El Niño, el calentamiento del mar frente a la costa peruana puede asociarse con lluvias intensas e inundaciones. En 2017, ríos y quebradas normalmente secas se activaron rápidamente y los impactos alcanzaron amplias zonas de la costa.”

Fuente para este relato:
[**SENAMHI — El Niño Costero 2017**](https://idesep.senamhi.gob.pe/portalidesep/idesep_tema_evento_el_nino_la_nina_nino_2017.jsp)

## Nota

Evitar presentar “Súper Niño” como una categoría técnica. Si se menciona, usarlo solo como expresión popular.

---

# Diapositiva 2 — El problema tiene nombre: Chosica

**Tiempo: 60 s**

## Visual

- mapa de Chosica;
- quebradas destacadas;
- imagen histórica de huaico;
- si se puede, superponer zonas urbanas.

## Mensaje

### No queremos saber solamente dónde ocurrió.
### Queremos anticipar dónde el terreno es más susceptible.

El IGP documenta que en Chosica existen quebradas como California, Quirio, Pedregal, La Libertad y Corrales que se han activado históricamente bajo fuertes precipitaciones y eventos de El Niño.

Fuente:
[**IGP — Análisis y evaluación histórica de precipitaciones en Chaclacayo, Chosica y áreas aledañas**](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)

---

# Diapositiva 3 — Perú sí monitorea; nuestra pregunta es distinta

**Tiempo: 55 s**

## Visual

Línea temporal:

```text
PREPARACIÓN / PLANIFICACIÓN             ALERTA INMINENTE
───────────────┬────────────────────────────────────────
        antes del evento                     minutos
```

## Guion

“Perú no parte de cero. El IGP opera CENDEHUA en las quebradas Huaycoloro y Río Seco. El sistema usa cámaras y sensores y puede generar alertas de hasta aproximadamente 30 minutos antes de que el flujo alcance la zona urbana cercana.”

Fuente:
[**CENDEHUA — Instituto Geofísico del Perú**](https://www.gob.pe/41855-centro-de-monitoreo-de-deslizamientos-y-huaicos-cendehua)

“Nosotros no buscamos reemplazar ese sistema. Nuestra pregunta ocurre antes: ¿podemos usar imágenes, terreno y clima para estimar qué zonas presentan mayor susceptibilidad?”

### Mensaje clave

**Complementar monitoreo instrumental con análisis predictivo basado en datos.**

---

# Diapositiva 4 — Objetivo

**Tiempo: 45 s**

## Objetivo general

### Desarrollar un prototipo de IA multimodal capaz de estimar, píxel a píxel, zonas susceptibles a deslizamientos, integrando información satelital, topográfica y climática, y estudiar su transferencia a Chosica.

## Pregunta experimental

### ¿Agregar contexto climático mejora la segmentación obtenida solo con terreno e imágenes?

---

# Diapositiva 5 — El dataset que permite aprender píxel a píxel

**Tiempo: 75 s**

## Visual

Usar una figura propia construida a partir de un patch del dataset:

1. RGB;
2. NIR/SWIR o NDVI;
3. DEM;
4. MASK.

## Texto

### Sen12Landslides / S12LS-LD

- 4,988 patches Sentinel-2 anotados en S12LS-LD;
- 128×128;
- 10 m/píxel;
- 10 bandas Sentinel-2;
- DEM;
- 15 pasos temporales;
- máscara;
- fecha y geolocalización.

Fuentes:

- [Dataset Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)
- [Paper en Scientific Data](https://doi.org/10.1038/s41597-025-06167-2)
- [Repositorio oficial](https://github.com/PaulH97/Sen12Landslides)

## Frase

> “Tenemos algo que nuestros datos locales todavía no poseen: ejemplos donde conocemos tanto la observación satelital como la región que terminó siendo anotada como deslizamiento.”

> ### [CORRECCIÓN 2026-08-13] — números verificados y una salvedad que conviene decir
>
> Usamos el set **completo** de Sentinel-2, no sólo los 4,988 de `S12LS-LD`:
> **13,628 patches, 49.4 % anotados**, en **16 regiones**. Bajamos y abrimos los 13,628.
>
> Tres cosas que verificamos abriendo los archivos y que conviene mencionar si preguntan,
> porque demuestran que trabajamos el dato y no la documentación:
>
> - la **máscara es estática**: los 15 pasos temporales son idénticos, así que la etiqueta
>   es un atributo del patch y no un estado futuro;
> - el **DEM no es de 10 m**: es WorldDEM-30 replicado, y derivar la pendiente ignorando
>   eso metía bandas artificiales de 60°;
> - el **19 % de los patches anotados agrupa varios eventos** (uno tiene 6 entre 2016 y
>   2022): su máscara es la unión y ninguna ventana de lluvia la explica, así que los
>   excluimos del experimento climático.
>
> **No decir "10 m/píxel" a secas.** Las bandas espectrales sí; el DEM es de 30 m.

---

# Diapositiva 6 — Nuestra innovación: enriquecer el dataset con clima

**Tiempo: 80 s**

## Visual

```text
Sen12Landslides
       │
       ├── Sentinel-2
       ├── DEM
       ├── MASK
       └── fecha + ubicación
                 │
                 ▼
        Google Earth Engine
          ┌──────┴───────┐
        IMERG         ERA5-Land
          │               │
    precipitación     humedad suelo
    24/72h/7d         escorrentía
          └──────┬────────┘
                 ▼
          DATASET MULTIMODAL
```

## Fuentes

IMERG:
[**NASA GPM IMERG V07 — Earth Engine**](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)

ERA5-Land:
[**ECMWF ERA5-Land Hourly — Earth Engine**](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

Sen12:
[**Sen12Landslides**](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)

## Guion

“El dataset original no incorpora todas las variables meteorológicas que queremos utilizar. Pero sí conserva fecha y ubicación. Eso nos permite reconstruir retrospectivamente las condiciones climáticas previas a cada evento mediante Google Earth Engine.”

## Mensaje innovador

> **No solo entrenamos una red: construimos una versión enriquecida y multimodal del problema.**

> ### [CORRECCIÓN 2026-08-13] — el diagrama cambia: la fuente es ERA5 vía Open-Meteo, no GEE
>
> Google Earth Engine exige registrar un proyecto de Google Cloud desde el navegador y no
> teníamos credenciales. Para no bloquear el proyecto usamos el archivo histórico de
> **Open-Meteo** (ERA5 / ERA5-Land), sin credenciales.
>
> ```text
> Sen12Landslides
>        ├── Sentinel-2 pre-evento (frame menos nublado, elegido con SCL)
>        ├── DEM (30 m) -> pendiente
>        ├── MASK
>        └── fecha del evento + ubicación WGS84
>                  │
>                  ▼
>         Open-Meteo (archivo histórico)
>           ┌──────┴────────┐
>         ERA5           ERA5-Land
>      precipitación    humedad de suelo
>       horaria ~25 km      ~9 km
>           └──────┬────────┘
>                  ▼
>           DATASET MULTIMODAL — 20 canales
> ```
>
> **Números para la diapositiva:** el clima antecedente de **5,417 patches** se extrajo con
> sólo **471 consultas** en 2 min 25 s, deduplicando por celda climática y fecha. Cero
> valores faltantes en lluvia.
>
> **Validación que da confianza y se cuenta en 10 segundos:** reproyectamos el centro de un
> patch de `chimanimani` y cayó en 32.8 °E, 20.0 °S, frontera Zimbabue–Mozambique; su fecha
> de evento es 2019-03-15, el día del landfall del **ciclón Idai**. La consulta devolvió
> **604.8 mm en 9 días y 29.6 mm/h de máximo**. Los metadatos y la física cierran.
>
> **Dos sustituciones que hay que declarar, no esconder:**
> `RainMax30 → RainMax1h` (los 30 min son exclusivos de IMERG, que necesita GEE) y
> `Runoff24 → SoilMoisture_7_28cm` (Open-Meteo no expone `runoff`). Siguen siendo 20 canales.

---

# Diapositiva 7 — ¿Qué ve la IA?

**Tiempo: 60 s**

## Visual

Representar grupos, no veinte etiquetas pequeñas.

### ESPECTRAL
10 bandas Sentinel-2  
Fuente: [Sentinel-2 SR Harmonized](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)

### TERRENO
DEM + pendiente  
Fuente DEM del dataset: [Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)

### ÍNDICES
NDVI + NDMI  
Calculados a partir de bandas [Sentinel-2](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)

### CLIMA
*[CORRECCIÓN 2026-08-13] — lista final, la que realmente se extrajo:*

- lluvia 24 h;
- lluvia 72 h;
- lluvia 7 días;
- **máxima lluvia horaria** (no de 30 min: eso requiere IMERG vía GEE);
- humedad del suelo 0–7 cm;
- **humedad del suelo 7–28 cm** (en lugar de runoff, que Open-Meteo no expone).

Fuente: [archivo histórico de Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api)
(ERA5 / ERA5-Land). IMERG y ERA5-Land vía Earth Engine quedan como mejora futura:
- [IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)
- [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

> **Cómo evitamos mirar el futuro, en una frase.** Las ventanas son semiabiertas
> `[D−Δ, D)` y el corte es la medianoche del día del evento: si el huaico ocurrió a las
> 03:00, esa lluvia queda **fuera**. Del lado de la imagen sólo se consideran frames
> anteriores al evento, y se elige el **menos nublado** usando la máscara de escena SCL —
> la mediana de nubosidad del frame elegido quedó en **0.0** y el 98.9 % por debajo de 0.1.

## Frase

> “Para la red, una imagen deja de ser solo RGB: se convierte en un conjunto de capas que describen terreno, superficie y contexto climático.”

---

# Diapositiva 8 — Un experimento, dos modelos

**Tiempo: 80 s**

## Visual

```text
MODELO A                         MODELO B
────────                         ────────
Sentinel-2                       Sentinel-2
DEM                              DEM
pendiente                        pendiente
NDVI / NDMI                      NDVI / NDMI
                                 + CLIMA
      │                              │
      └──────── U-NET 2D ────────────┘
                     │
                     ▼
            mapa píxel a píxel
```

## Modelo

**U-Net 2D**

Paper original:
[**U-Net — Ronneberger et al. (2015)**](https://arxiv.org/abs/1505.04597)

## Guion

“No estamos comparando cinco redes. Queremos responder una sola pregunta: si mantenemos la misma U-Net, ¿qué cambia cuando añadimos las condiciones climáticas previas?”

> **[CORRECCIÓN 2026-08-13] — decir que la única diferencia es el clima, y poder probarlo.**
> A y B comparten arquitectura, semilla, hiperparámetros, split y normalización. La
> diferencia de parámetros entre ambos es **exactamente la primera convolución**:
> `(20 − 14) × 32 × 3 × 3 = 1,728` pesos sobre ~7.8 millones. Hay un test automático que
> falla si esa diferencia crece, para que nadie pueda atribuir una mejora de B a más
> capacidad.

---

# Diapositiva 8b — El experimento que de verdad responde la pregunta

**Tiempo: 90 s** · *[NUEVA — 2026-08-13]*

> Si sólo hay tiempo para una diapositiva técnica, **es esta**. Es lo que separa el
> proyecto de un ejercicio de entrenar una U-Net.

## El problema que encontramos al inspeccionar el split oficial

```text
4,988 patches de S12LS-LD
  -> el 100 % son POSITIVOS  (mínimo 50 píxeles anotados, ninguno con cero)
  -> train y test COMPARTEN las 13 regiones
```

## Por qué eso rompe el experimento

Dos maneras de fallar, y las dos dan un resultado que no se puede interpretar:

1. **El clima entra como canal constante en todo el patch.** Si todos los patches tuvieron
   evento, un valor constante no puede decidir *qué píxel* se deslizó — que es la tarea.
   Resultado esperado: `B ≈ A`, casi por construcción.
2. **El clima puede funcionar como identificador de región.** Si el test comparte región
   con el train, un `B > A` sería memorización geográfica, no física.

## Qué hicimos

| Protocolo | Qué mide |
|---|---|
| **Split oficial** | Comparable con el benchmark publicado. Se reporta con la salvedad de que train y test comparten región. |
| **Leave-region-out** | Entrenamos en unas regiones y evaluamos en **otras que el modelo nunca vio**. |
| **Negativos emparejados** | Agregamos patches sin deslizamiento, cada uno con la fecha del positivo más cercano de su región: *"acá también llovió lo mismo, ese día, y no falló nada"*. |

Regiones de test, elegidas por **diversidad de régimen climático y no por tamaño**:
monzón de la India (`thrissur`), templado de Japón (`hokkaido`), árido/deshielo de Asia
Central (`kyrgyzstan2`) y China. Cuatro regímenes, tres continentes, ninguno visto en
entrenamiento.

## La frase que hay que decir

> **“Leave-region-out no es un tecnicismo: es literalmente el ensayo de lo que le vamos a
> pedir al modelo en Chosica, que es una cuenca que no está en el dataset.”**

## Y el número incómodo que vamos a mostrar igual

*(completar con la tabla final de `data/results/ablation_summary.csv`)*

El rendimiento **cae fuerte** al pasar del split oficial a regiones no vistas. Eso no es un
fracaso del método: es la medición honesta de cuánta adaptación de dominio hace falta antes
de prometer cualquier cosa en Perú. Un proyecto que no mide esto no sabe si su número sirve.

---

# Diapositiva 9 — No basta con Accuracy

**Tiempo: 75 s**

El [benchmark oficial de Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides) utiliza métricas de la clase de deslizamiento como Precision, Recall, F1, IoU y AP debido al fuerte desbalance.

Mostrar solo cuatro en grande:

## IoU — Intersection over Union
¿Cuánto se superponen la zona real y la predicha?

## Recall
¿Cuánto de la zona positiva real encontramos?

## Precision
¿Cuánto de lo que marcamos como positivo era correcto?

## F1
Balance entre Precision y Recall.

En pequeño:

**PR-AUC / AP** para evaluar el comportamiento de una clase positiva poco frecuente.

## Frase

> “Una Accuracy alta puede esconder un modelo que simplemente aprende a decir ‘no’ en casi todo el mapa.”

Fuente de contexto del desbalance:
[Sen12Landslides benchmark](https://github.com/PaulH97/Sen12Landslides)

---

# Diapositiva 10 — El salto a Chosica

**Tiempo: 80 s**

## Visual izquierda

### Entrenamiento global
Sen12Landslides  
**10 m/píxel**

Fuente:
[Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)

## Visual derecha

### Información local
Ortofoto de dron  
**≈3 cm/píxel**, según los datos proporcionados por el equipo.

Añadir capas locales:

- topografía;
- pendiente;
- litología;
- suelo;
- quebradas;
- uso de suelo;
- Manning;
- peligros GEOCATMIN.

## Pipeline

```text
ENTRENAMIENTO GLOBAL
Sen12 + clima
       ↓
     U-Net
       ↓
TRANSFERENCIA
       ↓
Sentinel-2 Chosica
+ clima global
+ PISCO / ANA
+ información local
       ↓
Mapa de susceptibilidad
```

### Fuentes externas para la transferencia

- [Sentinel-2 — Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
- [IMERG — Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)
- [ERA5-Land — Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)
- [SENAMHI / PISCO](https://www.senamhi.gob.pe/?p=sequias)
- [IGP — información histórica de Chosica](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)

## Frase

> “Aprendemos donde existen etiquetas y llevamos ese conocimiento a un territorio donde contamos con información local mucho más detallada.”

---

# Diapositiva 11 — Impacto

**Tiempo: 65 s**

## Social

Mejor información para planificación y prevención en zonas expuestas.

El IGP destaca que los huaicos en Lurigancho-Chosica afectan población, infraestructura y servicios esenciales.  
Fuente: [CENDEHUA / IGP](https://www.gob.pe/41855-centro-de-monitoreo-de-deslizamientos-y-huaicos-cendehua)

## Económico

Los eventos históricos de Chosica han afectado infraestructura vial y urbana, incluyendo la Carretera Central.  
Fuente: [IGP — estudio histórico de Chosica](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)

## Científico

Construcción de un pipeline que combina:

- dataset multitemporal;
- topografía;
- clima antecedente;
- segmentación píxel a píxel.

Fuente del dataset base:
[Sen12Landslides](https://doi.org/10.1038/s41597-025-06167-2)

## Tecnológico

Uso de fuentes abiertas/reproducibles:

- [Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)
- [Earth Engine / IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)
- [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)
- [Sentinel-2](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)

---

# Diapositiva 12 — Qué logramos y qué falta

**Tiempo: 55 s**

## Logrado

Solo marcar aquello que realmente esté terminado antes de exponer.

Ejemplos:

- ✓ problema delimitado;
- ✓ dataset principal seleccionado;
- ✓ datos locales inventariados;
- ✓ arquitectura definida;
- ✓ pipeline climático diseñado;
- ✓ protocolo de evaluación establecido.

## Pendiente

- entrenamiento completo;
- enriquecimiento completo de los 4,988 patches;
- transferencia cuantitativa a Chosica;
- validación operacional.

> ### [CORRECCIÓN 2026-08-13] — la lista real, que es bastante más fuerte
>
> **Logrado y verificado:**
> - ✓ 13,628 patches Sentinel-2 descargados, extraídos e **inspeccionados uno por uno**;
> - ✓ tres afirmaciones del propio documento técnico **refutadas con datos** (máscara
>   estática, coordenadas UTM y no lat/lon, `pre_post_dates` como índices con 99.67 % de
>   confirmación sobre 5,417 patches);
> - ✓ un **bug de datos en el DEM** detectado y corregido eligiendo el operador contra una
>   rampa analítica de pendiente conocida;
> - ✓ clima antecedente real de **5,417 patches**, con prevención de fuga temporal
>   auditable en un solo módulo;
> - ✓ **negativos con control emparejado** en espacio y tiempo (6,363 patches);
> - ✓ **dos protocolos de evaluación**, uno de ellos leave-region-out;
> - ✓ **A y B entrenados** en ambos protocolos;
> - ✓ pipeline reproducible con **183 tests automáticos**.
>
> **Pendiente, dicho sin adornos:**
> - IMERG a 30 min y `Runoff24` reales, que requieren credenciales de Earth Engine;
> - transferencia cuantitativa a Chosica (hoy tenemos el proxy leave-region-out, no la
>   cuenca del Rímac);
> - la ortofoto de 3 cm **no se usó**: no se mete en una CNN entrenada a 10 m sin un paso
>   explícito de adaptación de resolución;
> - más épocas y varias semillas: las métricas son **preliminares**, con una sola semilla;
> - validación operacional e institucional.

## Guion

“Esta semana construimos un prototipo y un diseño experimental reproducible. No presentamos esto como una alerta operativa.”

La modalidad de prototipo está contemplada en `Presentacion de Proyectos 2026.pdf`, entregada por la organización del Winter Camp.

---

# Diapositiva 13 — De susceptibilidad a alerta

**Tiempo: 45 s**

```text
HOY
mapa de susceptibilidad espacial
        │
        ▼
SIGUIENTE ETAPA
PISCO / ANA + validación peruana
        │
        ▼
FUTURO
pronóstico meteorológico
        │
        ▼
riesgo dinámico / alerta anticipada
```

Referencia PISCO:
[SENAMHI](https://www.senamhi.gob.pe/?p=sequias)

Referencia a sistemas reales de alerta:
[CENDEHUA — IGP](https://www.gob.pe/41855-centro-de-monitoreo-de-deslizamientos-y-huaicos-cendehua)

## Mensaje

Nuestro MVP no reemplaza un sistema operacional. Busca aportar una capa predictiva espacial que pueda complementarlo.

---

# Diapositiva 14 — Cierre

**Tiempo: 20 s**

## Visual

Una imagen fuerte de una quebrada de Chosica.

## Frase final

### “No podemos evitar que una quebrada se active. Pero sí podemos transformar los datos que ya existen en información para anticiparnos mejor.”

Debajo:

**IA + observación satelital + clima + conocimiento local**

---

# Tiempo total aproximado

| Diapositiva | Tiempo |
|---|---:|
| 1 | 0:40 |
| 2 | 1:00 |
| 3 | 0:55 |
| 4 | 0:45 |
| 5 | 1:15 |
| 6 | 1:20 |
| 7 | 1:00 |
| 8 | 1:20 |
| 9 | 1:15 |
| 10 | 1:20 |
| 11 | 1:05 |
| 12 | 0:55 |
| 13 | 0:45 |
| 14 | 0:20 |

**Objetivo: ≈13 minutos.**

---

# Banco de preguntas del jurado — respuestas con número

*[NUEVA — 2026-08-13]* Cada respuesta tiene un dato medido detrás. No improvisar acá.

### “Su F1 es mucho más bajo que el benchmark del paper. ¿Por qué?”

Porque no es la misma comparación, y lo decimos antes de que lo pregunten. El benchmark
(ConvGRU 0.59, U-ConvLSTM 0.63, Unet3D 0.59, U-TAE 0.55) son modelos **espacio-temporales**
que usan los 15 pasos, entrenados **100 épocas con 3 semillas**. Nosotros usamos **un solo
frame pre-evento**, una U-Net 2D, 60 épocas y una semilla. El objetivo del proyecto no es
batir el benchmark: es la **ablación controlada** de si el clima aporta.

### “¿Cómo saben que el modelo no está viendo la cicatriz del deslizamiento?”

Tres candados. La máscara es **estática**, así que no hay etiqueta futura que copiar. Sólo
se usan frames con índice ≤ el último anterior al evento, verificado contra las fechas y no
contra el metadato. Y las ventanas climáticas son semiabiertas con corte a la medianoche del
día del evento: si el huaico fue a las 03:00, esa lluvia queda afuera.

### “¿Por qué no usaron IMERG como decía el documento?”

Porque Earth Engine exige registrar un proyecto de Google Cloud desde el navegador y no
teníamos credenciales. En lugar de detener el proyecto, usamos ERA5 vía Open-Meteo y
**declaramos las dos sustituciones**. El pipeline escribe el mismo CSV, así que IMERG entra
sin tocar nada más.

### “¿El clima realmente aporta algo?”

Acá está el resultado más honesto y hay que darlo con el número. Con los negativos
emparejados, el **62 % de los pares positivo/negativo tiene features climáticas bit a bit
idénticas**, porque caen en la misma celda de ERA5 el mismo día. La diferencia emparejada
mediana es **0.0 en las seis variables**. A ~25 km de resolución, la precipitación **no
puede** explicar por qué una ladera falló y la vecina no.

Eso no invalida el proyecto: lo redirige. Dice que la susceptibilidad la explica el terreno,
y que una alerta necesita intensidad **sub-grilla** — que es exactamente por qué el IGP
mide con pluviómetros y cámaras en la quebrada, y no con reanálisis global.

### “Un patch mide 1.28 km y la celda climática 25 km. ¿No es un problema?”

Sí, y es la limitación principal. El clima es **contexto escalar del patch**, no un campo
espacial. Expandirlo a un canal de 128×128 es una conveniencia para que entre por la misma
U-Net, no una pretensión de resolución. Lo decimos en la diapositiva de limitaciones.

### “¿Cuántos eventos independientes tienen realmente?”

**223 fechas de evento distintas en 16 regiones.** Los 13,628 patches no son 13,628
observaciones independientes: la potencia estadística para detectar el aporte del clima está
limitada por los eventos, no por los patches.

### “¿Por qué no usaron la ortofoto de dron de 3 cm?”

Porque no se mete una ortofoto de 3 cm en una CNN entrenada con Sentinel-2 a 10 m sin un
paso explícito de adaptación de resolución y de dominio. Preferimos no hacerlo antes que
hacerlo mal y reportar un número que no significa nada.

### “¿Esto sirve para alertar en Chosica mañana?”

No, y no lo vamos a decir de otra manera. Lo que tenemos es una **capa de susceptibilidad
espacial** y una medición de cuánto se degrada al cambiar de región. Una alerta necesita
pronóstico meteorológico, validación con SENAMHI y ANA, y respaldo institucional.

---

# Qué NO poner en las diapositivas

No mostrar:

- todos los hiperparámetros;
- fórmulas largas;
- detalles de PyTorch;
- configuraciones completas de XGBoost;
- arquitectura U-Net bloque por bloque;
- tablas gigantes.

Eso queda para preguntas y para el documento técnico.

---

# Banco de imágenes y fuentes sugeridas

## El Niño / costa peruana
[SENAMHI — El Niño Costero 2017](https://idesep.senamhi.gob.pe/portalidesep/idesep_tema_evento_el_nino_la_nina_nino_2017.jsp)

## Chosica
[IGP — estudio histórico de precipitaciones y activación de quebradas](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)

## Monitoreo peruano
[CENDEHUA — IGP](https://www.gob.pe/41855-centro-de-monitoreo-de-deslizamientos-y-huaicos-cendehua)

## Información geodinámica
[Zonifica Perú — IGP](https://zonificaperu.igp.gob.pe/)

## Dataset / ejemplos multibanda
[Sen12Landslides — Hugging Face](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)

## Paper / figuras
[Sen12Landslides — Scientific Data](https://doi.org/10.1038/s41597-025-06167-2)

## Datos climáticos
- [IMERG — Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)
- [ERA5-Land — Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

## Sentinel-2
[Sentinel-2 SR Harmonized — Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)

## Arquitectura
[U-Net original](https://arxiv.org/abs/1505.04597)

---

# Referencias para la última diapositiva / backup

1. Höhn, P. et al. (2025). *A Spatio-Temporal Dataset for Satellite-Based Landslide Detection*.  
   https://doi.org/10.1038/s41597-025-06167-2

2. Sen12Landslides dataset.  
   https://huggingface.co/datasets/paulhoehn/Sen12Landslides

3. Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net*.  
   https://arxiv.org/abs/1505.04597

4. NASA GPM IMERG V07 — Google Earth Engine.  
   https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07

5. ECMWF ERA5-Land Hourly — Google Earth Engine.  
   https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY

6. SENAMHI — El Niño Costero 2017.  
   https://idesep.senamhi.gob.pe/portalidesep/idesep_tema_evento_el_nino_la_nina_nino_2017.jsp

7. IGP — Análisis histórico de precipitaciones en Chosica.  
   https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111

8. IGP — CENDEHUA.  
   https://www.gob.pe/41855-centro-de-monitoreo-de-deslizamientos-y-huaicos-cendehua
