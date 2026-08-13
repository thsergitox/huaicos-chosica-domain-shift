# Documento de planeamiento — Último día del proyecto

> **Dataset principal:** [Sen12Landslides / S12LS-LD](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)  
> **Paper principal:** [Höhn et al. (2025)](https://doi.org/10.1038/s41597-025-06167-2)  
> **Código oficial:** [GitHub](https://github.com/PaulH97/Sen12Landslides)

## Objetivo del día

No intentaremos construir un sistema operacional completo.

El objetivo será llegar a la presentación con:

1. problema bien definido;
2. dataset real inspeccionado;
3. pipeline técnicamente reproducible;
4. ejemplo de enriquecimiento climático;
5. arquitectura cerrada;
6. idealmente un entrenamiento preliminar;
7. visualizaciones suficientes para demostrar viabilidad.

Las indicaciones del Winter Camp permiten explícitamente presentar un prototipo bien fundamentado aunque no exista implementación completa.  
**Fuente interna:** `Presentacion de Proyectos 2026.pdf`, entregada por la organización.

---

# Prioridad 0 — No cambiar más la idea

Desde este momento se congelan:

**Dataset:** [Sen12Landslides / S12LS-LD](https://huggingface.co/datasets/paulhoehn/Sen12Landslides).

**Input:** Sentinel-2 pre-evento + DEM + índices + clima.

**Modelo:** U-Net 2D. Paper original: [Ronneberger et al. (2015)](https://arxiv.org/abs/1505.04597).

**Target:** máscara binaria píxel a píxel.

**Experimento:** sin clima vs. con clima.

**Caso de aplicación:** Chosica.

**Modelo tabular:** opcional — [XGBoost](https://doi.org/10.1145/2939672.2939785).

> ### ⚠️ [ENMIENDA 2026-08-13] — qué del congelamiento se mantiene y qué cambió
>
> Se **mantiene congelado**: input (S2 pre-evento + DEM + índices + clima), modelo
> (U-Net 2D), target (máscara binaria píxel a píxel), experimento (sin clima vs. con clima),
> caso de aplicación (Chosica), tabular opcional (XGBoost).
>
> **Cambia el alcance del dataset**, porque `S12LS-LD` solo no permitía responder la pregunta:
> sus 4,988 patches son **100 % positivos** y salen de **13 eventos**, con train y test
> compartiendo región. Ver el análisis de los dos modos de falla en
> [`decisiones_verificadas_2026-08-13.md`](./decisiones_verificadas_2026-08-13.md) §4.
>
> Se agrega: **(a)** un protocolo *leave-inventory-out* junto al split oficial, y **(b)** los
> patches **no anotados** del set completo de S2 (13,628 patches, 50.6 % sin anotar), que ya
> vienen en los mismos `.tar.gz` y por tanto no cuestan descarga extra.
>
> **Cambia la fuente climática**: Open-Meteo (ERA5 / ERA5-Land) en lugar de GEE, porque GEE
> exige registro humano en el navegador y no había credenciales. `RainMax30 → RainMax1h` y
> `Runoff24 → SoilMoisture_7_28cm`. GEE se enchufa después sin tocar nada más.

---

# Prioridad 1 — Preparar muestra real del dataset

El [repositorio oficial](https://github.com/PaulH97/Sen12Landslides) y [dataset](https://huggingface.co/datasets/paulhoehn/Sen12Landslides) documentan la tarea S12LS-LD y los patches Sentinel-2.

No descargar necesariamente todo.

Objetivo inicial:

**300–500 patches.**

Si funciona:

**1,000 patches.**

Si tiempo y ancho de banda permiten:

**4,988 completos.**

> ### [ENMIENDA 2026-08-13] — se descarga el set completo, y el submuestreo era una trampa
>
> Dos mediciones cambian esta prioridad:
>
> 1. **Ancho de banda real: ~41 MB/s** (1.5 GB en 37 s, cronometrado). Los 39.4 GB de
>    `data_harmonized/s2/` bajan en ~16 min. El submuestreo no ahorra nada relevante.
> 2. **Los `.tar.gz` están agrupados por región.** `tar -tzf s2_part01.tar.gz` da 500
>    entradas, **las 500 de `chimanimani`**. Bajar "300–500 patches" habría dado un dataset
>    de **una sola región**, inútil para evaluar generalización.
>
> Se descargan las 28 partes → 13,628 patches de S2 (los 4,988 de `S12LS-LD` más los no
> anotados que ahora sí se usan como negativos).
>
> **Y no hace falta parsear los `.nc` para el metadata**: el repo oficial de GitHub trae
> `tasks/S12LS-LD/harmonized/s2/` con `splits.json` (3192/798/998), `norm.json` (media y
> desvío oficiales por banda + DEM) y `patch_locations.geojson` (**lon/lat reales en
> WGS84** de los 4,988). Los `.nc` sólo se abren para `event_date`, `pre_post_dates` y los
> píxeles.

Extraer para cada patch:

- archivo;
- `event_date`;
- `pre_post_dates`;
- coordenadas;
- CRS;
- B02–B12;
- DEM;
- MASK.

Fuente de estructura: [Sen12Landslides — GitHub](https://github.com/PaulH97/Sen12Landslides)

Generar:

`metadata.csv`

con una fila por patch.

---

# Prioridad 2 — Enriquecimiento Google Earth Engine

Por cada patch:

1. convertir posición a WGS84;
2. obtener fecha D;
3. consultar [GPM IMERG V07](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07);
4. consultar [ERA5-Land Hourly](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY);
5. calcular:

- Rain24;
- Rain72;
- Rain7d;
- RainMax30 → **RainMax1h** *[ENMIENDA 2026-08-13]*;
- SoilMoisture (0–7 cm);
- Runoff24 → **SoilMoisture_7_28cm** *[ENMIENDA 2026-08-13]*.

> ### [ENMIENDA 2026-08-13] — la fuente es Open-Meteo, no GEE
>
> GEE requiere registrar un proyecto de Google Cloud en el navegador y no había
> credenciales en la máquina (`~/.config/earthengine/` inexistente, sin `gcloud`). Se usa el
> [archivo histórico de Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api),
> sin credenciales, probado contra la API real:
>
> ```
> models=era5       hourly=precipitation           → 604.8 mm / 9 días, máx 29.6 mm/h   ✅
> models=era5_land  hourly=soil_moisture_0_to_7cm  → 0.49 m³/m³ (saturado)              ✅
> models=era5_land  hourly=precipitation           → 216/216 NaN                        ❌
> cualquiera        runoff                         → 216/216 NaN                        ❌
> ```
>
> El paso 1 sigue siendo necesario **y es donde estaba la trampa**: `center_lat`/`center_lon`
> de los `.nc` son coordenadas **UTM proyectadas**, no lat/lon. Se usa
> `patch_locations.geojson`, que ya trae WGS84.
>
> **Optimización:** los patches de un mismo inventario comparten `event_date` y caen en la
> misma celda climática. Se deduplica por `(celda, fecha)` antes de consultar, lo que baja
> miles de patches a unos cientos de llamadas.

Guardar:

`climate_features.csv`

[IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07) entrega precipitación con cadencia de 30 minutos.  
[ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY) contiene variables terrestres horarias, incluyendo humedad de suelo y runoff.

No descargar miles de imágenes climáticas.

Para el MVP, guardar seis variables agregadas por patch.

---

# Prioridad 3 — Construcción del tensor

Por cada muestra:

```text
10 bandas S2
+ DEM
+ slope
+ NDVI
+ NDMI
+ 6 climate
----------------
20 canales
```

Referencia Sentinel-2: [Google Earth Engine — Sentinel-2 SR Harmonized](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)

Guardar inicialmente como `.npz`, `.pt` o generar on-the-fly.

---

# Prioridad 4 — Primer entrenamiento

Modelo principal: [U-Net 2D](https://arxiv.org/abs/1505.04597).

Primero Modelo A:

**sin clima.**

Si corre correctamente:

entrenarlo aproximadamente 15–20 epochs como prueba.

Registrar:

- IoU;
- F1;
- Precision;
- Recall.

Estas métricas también aparecen en los benchmarks de [Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides) para la clase de deslizamiento.

Después Modelo B:

**misma U-Net + clima.**

Incluso si únicamente conseguimos 10–15 epochs por modelo, sirve como resultado preliminar, siempre reportándolo como tal.

---

# Prioridad 5 — Figuras mínimas

Necesitamos al menos cinco visualizaciones.

## Figura 1 — Chosica

Mapa de Chosica y quebradas.

Referencias útiles:

- [IGP — análisis histórico de precipitaciones en Chosica/Chaclacayo](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)
- [IGP — Zonifica Perú](https://zonificaperu.igp.gob.pe/)

## Figura 2 — Datos propios

Ortofoto real de aproximadamente 3 cm/píxel proporcionada por el equipo.

**Fuente:** levantamiento/local data del proyecto.

## Figura 3 — Sen12Landslides

Ejemplo:

RGB pre-evento + DEM + máscara.

Fuentes:
- [Paper](https://doi.org/10.1038/s41597-025-06167-2)
- [Dataset](https://huggingface.co/datasets/paulhoehn/Sen12Landslides)

## Figura 4 — Arquitectura

Pipeline:

`Sen12 → fecha/posición → IMERG + ERA5-Land → U-Net`

Fuentes de datasets climáticos:
- [IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)
- [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

## Figura 5 — Ground truth vs predicción

Si todavía no existe una predicción:

`imagen → ground truth → salida esperada`

Debe rotularse:

**“Esquema del prototipo — no corresponde a un resultado experimental.”**

---

# Prioridad 6 — Resultado mínimo defendible

## Nivel A — Ideal

Modelo A entrenado.

Modelo B entrenado.

Comparación de métricas.

## Nivel B — Bueno

Modelo A entrenado.

Pipeline climático terminado.

Modelo B en entrenamiento.

## Nivel C — Aceptable

Dataset inspeccionado.

Variables climáticas reales extraídas para algunos patches.

Pipeline reproducible.

Arquitectura cerrada.

Sin resultados completos.

En ese escenario:

> “Nos presentamos como prototipo; el principal resultado de esta fase es la construcción y validación del pipeline multimodal.”

**Fuente de que el prototipo es una modalidad válida:** `Presentacion de Proyectos 2026.pdf` del Winter Camp.

---

# Qué NO hacer hoy

No entrenar:

- 3D U-Net;
- ConvLSTM;
- U-TAE;
- VGG;
- cinco modelos diferentes.

Las arquitecturas temporales más complejas sí aparecen en los benchmarks de [Sen12Landslides](https://doi.org/10.1038/s41597-025-06167-2), pero no son necesarias para el MVP.

No procesar la ortofoto completa de Chosica.

No construir interfaz web.

No intentar desplegar una alerta oficial.

No buscar hiperparámetros durante seis horas.

No descargar datos que no vayan a utilizarse.

---

# Distribución de trabajo para seis personas

## Persona 1 — Dataset

[Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides).

Descarga, inspección y selección del frame pre-evento.

## Persona 2 — Google Earth Engine

- [IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)
- [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

Entrega:

`climate_features.csv`

## Persona 3 — Datos Chosica

Seleccionar:

- ortofoto;
- mapa;
- GEOCATMIN;
- capas locales;
- ejemplos visuales.

Contexto institucional útil:

- [IGP — Chosica](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)
- [Zonifica Perú](https://zonificaperu.igp.gob.pe/)

## Persona 4 — Modelo

[U-Net](https://arxiv.org/abs/1505.04597) y entrenamiento.

## Persona 5 — Investigación / referencias

Priorizar:

- [El Niño Costero 2017 — SENAMHI](https://idesep.senamhi.gob.pe/portalidesep/idesep_tema_evento_el_nino_la_nina_nino_2017.jsp)
- [CENDEHUA — IGP](https://www.gob.pe/41855-centro-de-monitoreo-de-deslizamientos-y-huaicos-cendehua)
- [Chosica — IGP](https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111)
- [Sen12Landslides paper](https://doi.org/10.1038/s41597-025-06167-2)

## Persona 6 — PPT / storytelling

Construcción visual + ensayo.

---

# Cronograma de emergencia

## Bloque 1 — 1 hora

Congelar narrativa.

Preparar repositorio.

Descargar muestra de [Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides).

## Bloque 2 — 2 horas

Parser NetCDF.

Generar metadata.

Mostrar RGB + DEM + MASK.

Estructura documentada en: [GitHub Sen12Landslides](https://github.com/PaulH97/Sen12Landslides)

## Bloque 3 — 2 horas

Google Earth Engine.

Extraer clima para muestra inicial:

- [IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07)
- [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)

## Bloque 4 — 2 horas

Construir Dataset PyTorch.

Verificar shapes.

## Bloque 5 — 2–3 horas

Entrenar Modelo A.

## Bloque 6 — 2–3 horas

Entrenar Modelo B si da tiempo.

Mientras entrenan ambos:

el resto termina PPT.

---

# Hardware

Configuración de ingeniería propuesta para GPU de 6 GB:

- 128×128;
- batch size 8;
- FP16;
- U-Net base 32.

Si no entra:

`batch_size = 4`

Estos valores son decisiones del prototipo, no requisitos del [paper de U-Net](https://arxiv.org/abs/1505.04597) ni de [Sen12Landslides](https://doi.org/10.1038/s41597-025-06167-2).

---

# Checklist técnico

> *[ENMIENDA 2026-08-13] — checklist actualizado. Los ítems marcados ✅ ya están hechos y
> verificados; los nuevos salieron de la inspección del dataset real.*

- [x] ✅ Descargar ~~muestra~~ **set completo de S2** de [Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides) (28 partes, 39.4 GB).
- [x] ✅ Abrir un `.nc` y documentar su estructura real.
- [x] ✅ Obtener `event_date`.
- [x] ✅ Obtener `pre_post_dates` — **y descubrir que son índices, no conteos**.
- [x] ✅ Recuperar `splits.json`, `norm.json` y `patch_locations.geojson` del repo oficial.
- [x] ✅ Verificar que `MASK` es estática (idéntica en los 15 pasos) y `DEM` también.
- [x] ✅ Probar la API climática sin credenciales y validarla contra el ciclón Idai.
- [ ] Validar `time[pre] < event_date <= time[post]` sobre los 4,988 patches.
- [ ] Definir la fecha de referencia climática de los patches **no anotados** (sesga el contraste; hay que dejarlo escrito).
- [ ] Seleccionar el frame pre-evento **menos nublado** con `SCL` (tratar el 255 como nodata).
- [ ] Construir el split *leave-inventory-out* y registrar qué inventarios quedan en test.
- [ ] Mostrar RGB.
- [ ] Mostrar DEM.
- [ ] Mostrar MASK.
- [ ] Calcular NDVI usando bandas [Sentinel-2](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED).
- [ ] Calcular NDMI usando bandas [Sentinel-2](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED).
- [ ] Calcular pendiente.
- [ ] Convertir coordenadas.
- [ ] Consultar [IMERG](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07).
- [ ] Consultar [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY).
- [ ] Construir tensor 14 canales.
- [ ] Construir tensor 20 canales.
- [ ] Entrenar [U-Net](https://arxiv.org/abs/1505.04597) baseline (A) — split oficial.
- [ ] Entrenar U-Net + climate (B) — split oficial.
- [ ] Entrenar A — leave-inventory-out.
- [ ] Entrenar B — leave-inventory-out. **De acá sale la conclusión sobre el clima.**
- [ ] Exportar predicciones.
- [ ] Calcular IoU/F1/Precision/Recall.
- [ ] Hacer gráficos.
- [ ] Ensayar exposición.

---

# Regla de oro

**No sacrificar la presentación por intentar terminar el modelo.**

La organización evalúa también comprensión, metodología, innovación, impacto y comunicación.  
**Fuente:** `Presentacion de Proyectos 2026.pdf` del Winter Camp.

---

# Fuentes rápidas

- Sen12Landslides dataset: https://huggingface.co/datasets/paulhoehn/Sen12Landslides
- Sen12Landslides paper: https://doi.org/10.1038/s41597-025-06167-2
- Sen12Landslides GitHub: https://github.com/PaulH97/Sen12Landslides
- U-Net: https://arxiv.org/abs/1505.04597
- Sentinel-2 GEE: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- IMERG GEE: https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07
- ERA5-Land GEE: https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY
- PISCO/SENAMHI: https://www.senamhi.gob.pe/?p=sequias
- IGP Chosica: https://repositorio.igp.gob.pe/items/58daab07-5d95-49d2-9d8b-e1fc0bd57111
