# Registro de verificación y decisiones — 2026-08-13

> Este documento es la **fuente de verdad** sobre el estado real del dataset y las decisiones
> de diseño tomadas tras inspeccionarlo. Donde contradiga al
> [documento técnico](./documento_tecnico_huaicos_con_fuentes.md) o al
> [planeamiento](./planeamiento_ultimo_dia_huaicos_con_fuentes.md), manda este documento.
>
> Regla que se siguió: **nada acá está inferido de leer documentación**. Cada afirmación
> proviene de abrir los archivos, contar filas o golpear la API. Se indica el método.

---

## 1. Entorno verificado

| Recurso | Valor | Método |
|---|---|---|
| GPU | NVIDIA RTX 3060 Laptop, 6.09 GB | `nvidia-smi` |
| CUDA | 12.4, `torch.cuda.is_available() == True` | `torch 2.6.0+cu124` |
| RAM | 38 GiB | `free -h` |
| Disco libre | 153 GB al inicio | `df -h` |
| Ancho de banda HF | ~41 MB/s (1.5 GB en 37 s) | descarga cronometrada de `s2_part01.tar.gz` |

Consecuencia: los 39.4 GB de S2 harmonized se descargan en ~16 min. **No hace falta
submuestrear el dataset**, lo que elimina el plan de "300–500 patches" de la Prioridad 1.

---

## 2. Estructura real del dataset

### 2.1 Volumetría (vía `HfApi.repo_info(files_metadata=True)`)

```
repo completo ................ 170.52 GB
data_harmonized/s2/ ..........  39.42 GB  en 28 partes .tar.gz
inventories.zip ..............  22.2 MB
```

`data_harmonized/s2/` contiene los **13,628 patches de Sentinel-2** (el set completo),
de los cuales **49.4 % están anotados**. La tarea `S12LS-LD` (4,988 patches, 100 %
anotados) es un **subconjunto** definido por archivos de split que viven en el
[repo de GitHub](https://github.com/PaulH97/Sen12Landslides), no en Hugging Face.

### 2.2 Los `.tar.gz` están agrupados por región

`tar -tzf s2_part01.tar.gz` → 500 entradas, **las 500 de `chimanimani`**.

Consecuencia: descargar 2–3 partes habría dado un dataset de una sola región geográfica.
Por eso se descarga el set completo.

### 2.3 Archivos recuperados del repo oficial de GitHub

Estos tres archivos ahorran trabajo y garantizan comparabilidad con el benchmark publicado:

| Archivo | Contenido verificado |
|---|---|
| `tasks/S12LS-LD/harmonized/s2/splits.json` | `train 3192 / val 798 / test 998` = 4,988. Cada entrada: `id`, ruta `.nc`, `pixel_annotated`, `inventory` |
| `tasks/S12LS-LD/harmonized/s2/norm.json` | media y desvío oficiales por banda B02–B12 **y DEM**, para la versión *harmonized* |
| `tasks/S12LS-LD/harmonized/s2/patch_locations.geojson` | 4,988 features con **`lon`/`lat` reales en WGS84 (CRS84)**, `split`, `inventory`, `annotated_pixels`, `crs_original` |

---

## 3. Tres afirmaciones del documento técnico que resultaron falsas

Verificado abriendo `chimanimani_s2_1002.nc` y `chimanimani_s2_1000.nc` con `xarray`.

### 3.1 `MASK` NO es temporal — es estática, replicada 15 veces

```
MASK shape (15, 128, 128) dtype uint8 unique [0 1]
positivos por timestep: [89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89, 89]
```

La máscara es el mismo polígono rasterizado repetido en los 15 pasos temporales. El
loader oficial (`src/data/datasets.py`, `_extract_mask`) hace `isel(time=0)`.

**Consecuencia:** la preocupación del §5 del documento técnico ("no asumiremos que
cualquier frame puede utilizarse como etiqueta futura") queda resuelta: la etiqueta es
un atributo estático del patch. La fuga temporal **no puede entrar por la máscara**;
sólo puede entrar por los *frames de entrada* que elijamos y por el clima.

Lo mismo aplica a `DEM`: verificado `np.all(dem == dem[0]) == True`, es constante en el tiempo.

### 3.2 `center_lat` / `center_lon` NO son latitud y longitud

```
center_lat: 7790720.0
center_lon: 480640.0
crs: EPSG:32736
```

Son coordenadas **proyectadas UTM** (`center_lat` es un *northing*). Usarlas como
lat/lon manda la consulta climática al Golfo de Guinea.

**Decisión:** las coordenadas se toman de `patch_locations.geojson` (ya en WGS84). Para
los patches fuera de `S12LS-LD` (los no anotados) se reproyecta con `pyproj` desde el
`crs` del propio archivo.

Validación de que la reproyección es correcta: el centro de `chimanimani_s2_1002`
reproyectado da **32.815 °E, 19.980 °S** (frontera Zimbabue–Mozambique) y su
`event_date` es **2019-03-15**, que es exactamente el landfall del **ciclón Idai**.
Metadatos y geometría son mutuamente consistentes.

### 3.3 `pre_post_dates` son ÍNDICES, no conteos

Para `chimanimani_s2_1002`, con `event_date = 2019-03-15` y `pre_post_dates = {'pre': 8, 'post': 9}`:

```
índice:  0            7            8            9
fecha:   2018-09-06 … 2018-02-28   2019-03-10   2019-03-20
                                   ^ último pre  ^ primer post
```

`time[8] = 2019-03-10 < event_date` y `time[9] = 2019-03-20 > event_date`. Encaja exacto
como **índice del último frame pre-evento** y **primer frame post-evento**.

Interpretado como *conteo*, los frames pre serían 0–7 (hasta 2019-02-28) y el frame 8
—que es pre-evento— quedaría descartado o, peor, tratado como post.

**Esta hipótesis se valida sobre los 4,988 patches** antes de construir el tensor,
comprobando `time[pre] < event_date <= time[post]`. El resultado de esa validación se
anexa en §7.

---

### 3.4 El DEM NO tiene 10 m de resolución — y eso corrompía el canal de pendiente

El §4 del documento técnico habla de "resolución armonizada de 10 m". Eso vale para las
bandas espectrales, **no para el DEM**. Los valores crudos de `italy_s2_4778` lo delatan:

```
[[154 154 159 159 163 163 163 166]
 [154 154 159 159 163 163 163 166]   <- fila 0 idéntica a la fila 1
 [154 154 157 157 162 162 162 168]
 [153 153 157 157 162 162 162 168]
```

Es **Copernicus WorldDEM-30 replicado por vecino más cercano** a la grilla de Sentinel-2.
Medido sobre 34 patches con relieve: el **63 % de los pares adyacentes en `x` y el 70 % en
`y` tienen valor idéntico**, o sea un bloque efectivo de ~3 px.

**Consecuencia:** calcular el gradiente con paso de 10 m sobre esa escalera da cero dentro
de cada bloque y concentra todo el desnivel en el borde, dividido por 10 m en vez de 30.
El canal de pendiente salía con **bandas horizontales de hasta 60°** — visibles a simple
vista en la Fig. 2 de la primera versión.

**Cómo se eligió el arreglo (no por intuición).** Se construyó una rampa analítica de
pendiente **conocida** (20°), cuantizada a metros enteros y replicada 3× para simular el
remuestreo, y se midieron cuatro operadores:

| Operador | Media | Sesgo | Bandeado |
|---|---:|---:|---:|
| `np.gradient` @10 m (el que estaba) | 19.18 | −0.82 | **19.098** |
| `np.gradient` @30 m (la intuición obvia) | 6.91 | **−13.09** | 6.881 |
| `uniform_filter(3)` + `np.gradient` @10 m | 20.01 | **+0.01** | **0.083** |
| stencil ±3 px / 60 m | 20.01 | +0.01 | 0.043 |

La intuición obvia —"usá 30 m"— habría introducido un sesgo de **−13°**. El operador que
estaba acierta *en promedio* pero oscila entre 0° y 29° píxel a píxel. Se adoptó el
promediado por bloque más gradiente en la grilla nativa.

**Efecto en datos reales** (27 patches con relieve):

```
pendiente media:   20.23° -> 19.11°
pendiente máxima:  63.91° -> 47.29°
bandeado:           14.51 ->  4.19   (reducción 3.5x)
patches con máxima >70° (físicamente sospechosa):  6 -> 1
```

Implementado en `src/huaicos/features/terrain.py` mediante el parámetro explícito
`dem_posting_m`, que declara el espaciado **verdadero** del dato. Por defecto no suaviza,
así que el comportamiento sólo cambia donde se declara el remuestreo.

> **Nota:** este bug afectaba 1 de los 14 canales y por igual al Modelo A y al B, así que
> la comparación A vs B seguía siendo internamente válida. Pero deprimía el rendimiento
> absoluto y era visible en las figuras. Los resultados previos al arreglo quedaron
> archivados en `data/results_v1_slope_bug/` y **no deben reportarse**.

---

## 4. El problema de fondo: el experimento A vs B, como estaba escrito, no era interpretable

### 4.1 Evidencia

Contado sobre `splits.json` (los 4,988 patches de `S12LS-LD`):

```
pixel_annotated:  min 50   max 8911   patches con 0 positivos: 0
fracción positiva media: 620.7 / 16384 = 3.79 %
inventarios: 13
  italy 1802 | kyrgyzstan1 701 | newzealand 535 | chimanimani 349 | dominicamaria 349
  hiroshima 322 | indonesia 255 | thrissur 186 | kyrgyzstan2 170 | hokkaido 144
  itogon 82 | china 65 | usa 28
train ∩ test comparten inventario: SÍ
```

### 4.2 Los dos modos de falla

**El 100 % de los patches de `S12LS-LD` son positivos**, y provienen de **13 eventos**.

1. **El clima no puede discriminar dentro del patch.** La estrategia del §9 del documento
   técnico expande cada variable climática como un canal constante 128×128. Si *todos* los
   patches tuvieron evento, ese canal constante no aporta información para decidir **qué
   píxel** se deslizó — que es literalmente la tarea de segmentación. Predicción teórica:
   **B ≈ A**.

2. **El clima es un identificador de región disfrazado.** Con 13 eventos, las 6 variables
   climáticas toman esencialmente 13 combinaciones de valores: funcionan como un one-hot
   del inventario. Y como los splits oficiales reparten al azar **dentro** de cada
   inventario, el test comparte región con el train. Si sale **B > A, la causa más probable
   es memorización de región, no señal física**.

Ambos resultados posibles eran ininterpretables. No era un defecto de implementación:
era del diseño experimental.

### 4.3 Decisión tomada

Se ejecutan **tres cosas**, no una:

| # | Protocolo | Para qué sirve |
|---|---|---|
| 1 | **Split oficial** `S12LS-LD` (3192/798/998) | Referencia comparable con el benchmark publicado del paper. Se reporta como *in-region*. |
| 2 | **Leave-inventory-out** — train en ~10 inventarios, val en 1–2, test en 2–3 **nunca vistos** | Mata el modo de falla 2: el clima no puede memorizar una región que no vio. Es además el **proxy directo de la transferencia a Chosica**, que es el objetivo real del proyecto. |
| 3 | **Incorporar los patches NO anotados** del set completo de S2 (13,628 patches, 50.6 % sin anotar) | Mata el modo de falla 1: introduce varianza de etiqueta **a nivel patch**, de modo que el clima recupera poder discriminativo real (¿llovió y hubo evento vs. llovió y no hubo?). Costo de descarga: **cero**, ya están en los mismos 28 `.tar.gz`. |

Se entrenan **4 corridas**: A y B × (split oficial, leave-inventory-out). Estimado ~1–1.5 h
en la RTX 3060.

**Esto modifica la Prioridad 0** del planeamiento (que congelaba el dataset en `S12LS-LD`).
El congelamiento se mantiene para todo lo demás: input, modelo U-Net 2D, target,
experimento sin-clima vs con-clima, caso Chosica.

### 4.4 Caveat que hay que decir en la presentación

Los splits oficiales **no separan por inventario**, así que la referencia del punto 1
tiene autocorrelación espacial entre train y test. Se usa igual, por comparabilidad con
el benchmark, pero **la conclusión sobre el aporte del clima se saca del protocolo 2**,
no del 1.

---

## 5. Variables climáticas: Google Earth Engine no estaba disponible

### 5.1 Estado verificado

No existe `~/.config/earthengine/credentials`, no hay `gcloud`, `earthengine-api` no
está instalado. GEE exige registrar un proyecto de Google Cloud desde el navegador:
es una acción humana, no automatizable.

### 5.2 Ruta sin autenticación, probada contra la API real

Se probó el archivo histórico de **Open-Meteo** (derivado de ERA5 / ERA5-Land, sin
credenciales) sobre el centro de `chimanimani_s2_1002` en la ventana del ciclón Idai:

| Consulta | Resultado |
|---|---|
| `models=era5`, `hourly=precipitation` | **604.8 mm en 9 días, máx 29.6 mm/h, máx diario 336.5 mm** ✅ físicamente consistente con Idai |
| `models=era5_land`, `hourly=soil_moisture_0_to_7cm` | **0.49 m³/m³** (suelo saturado) ✅ |
| `models=era5_land`, `hourly=precipitation` | 216/216 NaN ❌ no disponible |
| `runoff` (cualquier modelo) | 216/216 NaN ❌ no disponible |

### 5.3 Decisión tomada

**Se arranca con Open-Meteo y GEE entra después si la autenticación llega a tiempo.**
El pipeline escribe el mismo `climate_features.csv` en ambos casos, así que GEE se
enchufa sin tocar el resto del proyecto.

Dos **sustituciones que hay que declarar** (no esconder) en el documento y en la charla:

| Variable del documento | Sustituto | Motivo |
|---|---|---|
| `RainMax30` — máx. intensidad 30 min | **`RainMax1h`** — máx. intensidad horaria | La cadencia de 30 min es exclusiva de IMERG, que requiere GEE |
| `Runoff24` — escorrentía acumulada 24 h | **`SoilMoisture_7_28cm`** — humedad de suelo 7–28 cm | `runoff` no está expuesto por Open-Meteo |

Las otras cuatro (`Rain24`, `Rain72`, `Rain7d`, `SoilMoisture`) quedan tal cual. El
modelo B sigue teniendo **20 canales**.

### 5.4 Limitación de resolución, agravada

El §23.2 del documento técnico ya advertía que el clima es más grueso que Sentinel-2.
Con esta ruta la brecha es **mayor** y hay que decirlo con el número correcto:

- ERA5 (lluvia): ~25 km
- ERA5-Land (humedad de suelo): ~9 km
- IMERG, si entra GEE: ~11 km
- Sentinel-2: 10 m

Un patch de 128 px = **1.28 km de lado**. Cae íntegro dentro de una sola celda climática
en los tres productos. La afirmación honesta es: **el clima es contexto escalar del
patch, no un campo espacial**. La expansión a canal 128×128 es una conveniencia de
implementación para que entre por la misma U-Net, no una pretensión de resolución.

### 5.5 Eficiencia de las consultas

Los patches de un mismo inventario están geográficamente agrupados y comparten
`event_date`. Se deduplica por `(celda de grilla climática, event_date)` antes de
consultar, lo que reduce miles de patches a unos pocos cientos de llamadas.

---

## 6. Detalles de implementación que surgieron de la inspección

- **`SCL` contiene el valor 255** (además de 2–8), que es *nodata*. Hay que tratarlo
  explícitamente, no promediarlo.
- **Hay frames nublados y hay que descartarlos.** En `chimanimani_s2_1000`, la media de
  B04 por timestep es `[611, 617, 642, 652, 545, 455, 375, 390, 381, 362, 2620, 413, …]`:
  el índice 10 es una nube. La selección del frame pre-evento **no puede ser
  "`time[pre]` a ciegas"**; se elige el frame pre-evento menos nublado usando `SCL`.
- **Los patches no anotados tienen los atributos vacíos**: `event_date`,
  `pre_post_dates`, `ann_id` y `ann_bbox` son strings vacíos, y `annotated: False`. Para
  esos patches hay que definir una fecha de referencia sintética (ver §7).
- El benchmark publicado en la tarjeta del dataset, con métricas **binarias** sobre
  Sentinel-2 + DEM, es la vara real de comparación:

  | Modelo | Precision | Recall | F1 | IoU | AP |
  |---|---:|---:|---:|---:|---:|
  | ConvGRU | 0.53 | 0.67 | 0.59 | 0.42 | 0.61 |
  | U-TAE | 0.41 | 0.86 | 0.55 | 0.38 | 0.69 |
  | Unet3D | 0.52 | 0.68 | 0.59 | 0.42 | 0.63 |
  | U-ConvLSTM | 0.55 | 0.73 | 0.63 | 0.46 | 0.67 |

  Son modelos **espacio-temporales** entrenados 100 épocas con 3 semillas. Nuestra U-Net
  2D mono-frame con 15–40 épocas va a quedar por debajo, y eso está bien: el objetivo del
  proyecto es la **comparación controlada A vs B**, no batir el benchmark. Hay que decirlo
  antes de que lo pregunten.

---

## 6.bis Corrección a §4.2: el clima NO es un one-hot de 13 regiones

Al escanear los 13,628 archivos apareció el número real: **223 fechas de evento
distintas** en **16 inventarios** (no 13 — `usa` del split oficial son en realidad
`usa_alaska` y `usa_puertorico`, y el set completo agrega `nepal` y `lanaodelnorte`).

La estimación de §4.2 de que las variables climáticas "toman esencialmente 13
combinaciones" era **pesimista y equivocada**. Con 223 fechas, el **modo de falla 2**
(el clima como identificador de región memorizable) es mucho más débil de lo estimado.

El **modo de falla 1** (canal constante por patch, incapaz de discriminar píxeles dentro
del patch) se mantiene intacto, y §9 lo cuantifica.

---

## 7. Los negativos: decisión y su consecuencia medida

### 7.1 La decisión

Cada patch no anotado hereda la fecha del **positivo anotado más cercano de su misma
región**. Implementado en `src/huaicos/dataset/negatives.py`.

Resultado sobre los datos reales:

```
nearest_positive    6818   negativos con control emparejado
event               5417   positivos con su propia fecha
sin_control         1393   descartados (su región no tiene ni un positivo anotado)

distancia al positivo emparejado: media 12.7 km, mínimo 1.3 km, máximo 117.8 km
cohorte final tras clima y nubes: 11,744 patches -> 5,392 positivos + 6,352 negativos
```

El negativo significa: *"acá también llovió lo mismo, ese mismo día, y no falló nada"*.
La alternativa —darles un día tranquilo cualquiera— habría hecho que el clima separase
las clases de forma trivial (llovió mucho vs. no llovió), y entonces un `B > A` no
diría nada sobre susceptibilidad.

### 7.2 La consecuencia, medida

Un contraste **agrupado** de las medianas sugería que los positivos tuvieron más lluvia
antecedente que los negativos (rain7d 65.1 vs 52.3 mm). **Eso es un artefacto de
agrupamiento y no debe reportarse.** El diagnóstico correcto es **emparejado**: comparar
cada negativo contra *su* positivo, que comparten fecha y están a ~12.7 km.

Sobre los 6,317 pares con ambos miembros en la cohorte:

| Variable | Diferencia emparejada (mediana) | Pares con valor **idéntico** |
|---|---:|---:|
| rain24 | 0.0 | 66.0 % |
| rain72 | 0.0 | 62.1 % |
| rain7d | 0.0 | 61.2 % |
| rain_max_1h | 0.0 | 64.2 % |
| soil_moisture_0_7 | 0.0 | 60.7 % |
| soil_moisture_7_28 | 0.0 | 61.4 % |

Y por región de test, la dirección **se invierte** en la mitad de los casos:

```
región          rain7d mediana:  negativos   positivos
thrissur                             47.2        47.2   (idénticas)
hokkaido                             44.6        45.9
kyrgyzstan2                          15.7        11.2   (negativos MÁS húmedos)
china                                31.9        21.4   (negativos MÁS húmedos)
```

**Conclusión medida:** con control emparejado, el canal climático **no lleva
información** sobre si un patch falló. Un 62 % de los pares positivo/negativo tiene
features climáticas bit a bit iguales, porque caen en la misma celda de ERA5 el mismo día.

Esto **no es un fracaso del proyecto: es su resultado más sólido.** Cuantifica por qué a
25 km de resolución la precipitación no puede explicar el patrón espacial de falla, y por
lo tanto por qué una alerta operativa en Chosica necesita intensidad **sub-grilla** y no
un promedio de celda. Es el mismo argumento que sostiene la literatura de umbrales
intensidad-duración medidos con pluviómetros locales, no con reanálisis.

---

## 7.bis Controles de integridad del pipeline

Ejecutados sobre los datos reales, no sobre fixtures.

**La caché reproduce las máscaras exactamente.** Comparando `positive_pixels` leído del
`.nc` contra la suma de la máscara cacheada: **5,410 de 5,410 coinciden, cero diferencias**.

**No hay fuga entre splits.** Sobre ambas cachés y ambos protocolos, cero filas y cero
`patch_id` compartidos entre train, val y test. Y el contraste central del §4 queda medido:

```
protocolo   inventarios compartidos entre train y test
official    13     <-- el problema
lio          0     <-- por construcción
```

**Nubosidad del frame elegido** (5,410 patches, selección por SCL): mediana **0.0**,
media 0.006, y **5,349 patches (98.9 %) por debajo de 0.1**. La selección cloud-aware
funciona; sólo 18 patches quedan fuera con el umbral de 0.30.

**Dos patches del dataset fuente son inconsistentes**: `hiroshima_s2_1427` y
`hiroshima_s2_1428` traen `annotated: True` con la máscara **completamente vacía**. Son
el 0.04 % de la cohorte y el epsilon del Dice los absorbe sin producir NaN, pero conviene
saber que existen.

---

## 8. Resultados experimentales

Fuentes: `data/results/ablation_summary.csv`, `ablation_summary_negatives.csv`,
`calibration_diagnostic.csv`, y `docs/resultados.md` (generado por `scripts/08_report.py`).
Los `run_*.json` traen la curva completa por corrida.

### 8.1 Cómo hay que leer estos números

Tres reglas, cada una respaldada por una medición de más abajo:

1. **Siempre contra el baseline trivial** (predecir todos los píxeles positivos:
   `F1 = 2p/(p+1)`, `AP = p`). Sin esa referencia, F1 0.18 y F1 0.02 parecen los dos malos
   cuando uno está 3× por encima y el otro es un fallo de calibración tapando un 2.35×.
2. **AP es la única métrica libre de umbral.** F1 e IoU dependen de un umbral que se elige
   en validación, y en evaluación cross-región esa elección falla sistemáticamente.
3. **El F1 a umbral óptimo del test es DIAGNÓSTICO, nunca un resultado**: usa la etiqueta
   de test para fijar un hiperparámetro. Sirve sólo para separar error de discriminación
   de error de calibración.

### 8.2 Tabla principal

`F1@opt` = F1 al umbral óptimo del test (diagnóstico). `×base` = veces el baseline trivial.

| Protocolo | Modelo | Mejor época | F1@opt ×base | AP ×base | Validez |
|---|---|---:|---:|---:|---|
| oficial | A sin clima | 58/60 | 3.12× | 3.74× | válido |
| oficial | B con clima | 57/60 | 3.30× | 3.86× | válido |
| región no vista | A sin clima | 12 | 1.29× | 1.27× | válido |
| región no vista | B con clima | 35 | 1.39× | 1.54× | válido |
| región no vista + negativos | A sin clima | 11 | 2.35× | 2.37× | válido |
| región no vista + negativos | B con clima | 4 | 3.11× | 3.09× | subentrenado |
| sólo lluvia | A sin clima | **1** | — | 1.16× | **inválido** |
| sólo lluvia | B con clima | **2** | — | 1.68× | **inválido** |

### 8.3 El hallazgo central: el clima aporta sólo si hay negativos

```
sin negativos:  A 1.29x -> B 1.39x   =  +8%   (dentro del ruido de una semilla)
con negativos:  A 2.35x -> B 3.11x   = +32%   (señal)
```

Esto **confirma empíricamente el modo de falla 1 anticipado en §4.2** antes de escribir
una línea de código: con el 100 % de los patches positivos, un canal climático constante
por patch no tiene nada que discriminar. Con negativos puede separar *llovió y falló* de
*llovió y no falló*.

Corolario que invierte el énfasis del documento técnico original: **el diseño de los datos
pesó más que agregar canales de entrada.** Los negativos llevan de 1.29× a 2.35×; los seis
canales climáticos, de 1.29× a 1.39×.

Advertencia sobre la comparación: los dos test no son idénticos. El de negativos son los
mismos 526 patches positivos **más** 621 negativos, así que la tarea cambia. La
normalización por baseline lo hace comparable pero no es una comparación perfectamente
limpia.

### 8.4 El error de calibración del umbral domina el F1 crudo

| Protocolo | Modelo | F1 reportado ×base | F1@opt ×base | Hueco de calibración |
|---|---|---:|---:|---:|
| oficial | A | 3.10× | 3.12× | 0.0013 |
| oficial | B | 3.24× | 3.30× | 0.0039 |
| región no vista | A | **0.48×** | **1.29×** | **0.0784** |
| región no vista | B | 1.38× | 1.39× | 0.0006 |
| + negativos | A | **0.45×** | **2.35×** | **0.0866** |
| + negativos | B | **0.31×** | **3.11×** | **0.1281** |

**Causa raíz:** en leave-region-out, `val` y `test` son regiones distintas con densidades
de deslizamiento distintas (val 0.96 % vs test 5.09 % = 5.3×; con negativos 0.28 % vs
2.33 % = 8.4×). En el split oficial no pasa (hueco 0.001–0.004) porque son las mismas
regiones.

Consecuencias:
- La aparente ventaja de `B` en leave-region-out (F1 0.0462 → 0.1337) era **casi toda un
  accidente de calibración**: el umbral de B (0.22) cayó sobre el óptimo (0.23). A umbral
  óptimo la ventaja real es +7.8 % en F1 y +20.8 % en AP.
- El **mejor modelo del proyecto** (`+negativos/B`, 3.11×) reportó el **F1 más bajo de toda
  la tabla** (0.31× baseline). Sin el diagnóstico habría parecido el peor.

### 8.5 Un arreglo propuesto que se midió y NO funciona

Se implementó `threshold_at_predicted_rate` para fijar el umbral por prevalencia de train,
sin usar etiquetas. **Gana en 2 de 6 corridas y pierde en 4** (tabla completa en el
docstring de la función y en `calibration_diagnostic.csv`). Sólo es correcto si
`prevalencia_train ≈ prevalencia_test`, que es justo lo que no se cumple al cambiar de
región. Se conserva porque está testeada y sirve cuando las prevalencias coinciden, pero
**no resuelve el shift de dominio**.

**La recomendación correcta es no umbralizar:** entregar susceptibilidad relativa continua
o en percentiles y evaluar por ordenamiento (AP), que es lo que mejor transfiere. Para
Chosica, además, no hay etiquetas con las que calibrar ningún umbral.

### 8.6 El protocolo `lio_rain` quedó diagnosticado pero no concluyente

Al filtrar los inventarios sísmicos quedan **6 regiones de lluvia** y una (`italy`) tiene
el 63 % de los patches. Con eso no alcanza para una partición de tres vías disjunta por
región: cualquier reparto deja `train` dominado por Italia y `val` o `test` con una sola
región. En la primera corrida ambos modelos seleccionaron la época **1 y 2** — el `val` de
una sola región da un AP demasiado ruidoso. Evidencia archivada en
`data/results_lio_rain_epoca1/`.

Es una **limitación estructural del dataset**, no de la implementación: el subconjunto
físicamente coherente es demasiado chico para el protocolo que la pregunta exige.

### 8.7 Notas de honestidad

- **Una sola semilla (42).** El ruido esperable en F1 ronda ±0.02, así que el +8 % del
  clima sin negativos **no es distinguible del ruido**. Sólo el +32 % con negativos es un
  efecto que probablemente sobreviva a intervalos de confianza.
- **Varias corridas no llegaron a plateau**: `oficial/A` eligió la época 58 de 60 y
  `oficial/B` la 57. Son un **piso**, no el techo de la arquitectura.
- **`+negativos/B` entrenó 4 épocas** antes de cortar. El mejor resultado del proyecto es
  también el más subentrenado.

### 8.8 Bugs propios encontrados durante la ejecución

Todos hallados midiendo, todos corregidos en código con test de regresión:

| # | Bug | Cómo se encontró | Efecto |
|---|---|---|---|
| 1 | DEM de 30 m tratado como 10 m | mirando el bandeado de la Fig. 2 | pendiente máx. 63.9°→47.3°; antes del arreglo el clima **parecía** aportar +0.027 F1 y al corregirlo bajó a +0.008 |
| 2 | `NormStats` materializaba 7.6 GB de RAM | revisando antes de la corrida con negativos | habría reventado con 8,300 patches |
| 3 | Split contaminado con 63 % de sismos en `val` | abriendo `inventories.zip`, que estaba en disco desde el primer paso | confundidor de primer orden en la ablación |
| 4 | Criterio de umbral propuesto que empeora | midiéndolo en las 6 corridas | evitó publicar una recomendación falsa |
| 5 | `pgrep -f` que se autodetectaba en un script | el log no avanzaba | 1 h de GPU perdida |

---

## 9. Pendientes de verificación

- [x] ✅ **Validado**: `pre_post_dates` son índices. Sobre los 5,417 patches anotados de
      un solo evento, `declared_pre` coincide con el índice recalculado desde las fechas
      en **5,399 casos (99.67 %)**. Las 18 excepciones son todas `declared_pre = None`
      (metadata ausente, en `kyrgyzstan1` y `kyrgyzstan2`): **cero contradicciones
      semánticas**. El pipeline recalcula siempre desde las fechas y sólo acepta el
      metadato si coincide.
- [x] ✅ **Definida y medida**: la fecha de referencia de los no anotados es la del
      positivo más cercano de su región. Ver §7, incluido el diagnóstico emparejado que
      muestra que el clima queda sin poder discriminante local.
- [x] ✅ **Registrada** la composición del split leave-inventory-out:
      `test = thrissur, hokkaido, kyrgyzstan2, china` (4 regímenes climáticos en 3
      continentes) y `val = itogon, newzealand, indonesia`. Elegidos por **diversidad
      climática, no por tamaño**: el greedy por tamaño dejaba sólo 3 regiones en train
      con `italy` copando el 76 %. Definido en `src/huaicos/dataset/protocols.py`.
- [ ] Autenticación de GEE: **pendiente de acción humana**. Sin ella, `RainMax30` sigue
      siendo `RainMax1h` y `Runoff24` sigue siendo `SoilMoisture_7_28cm`.
- [ ] Repetir el entrenamiento con más épocas: la primera corrida no llegó a plateau
      (mejor época = última).
- [ ] Los 1,393 patches `sin_control` (regiones sin ningún positivo anotado, como
      `lanaodelnorte`) quedan fuera. No es una pérdida grave, pero conviene decirlo.

---

## 8. Fuentes consultadas en esta verificación

- Tarjeta del dataset: <https://huggingface.co/datasets/paulhoehn/Sen12Landslides>
- Código oficial: <https://github.com/PaulH97/Sen12Landslides>
- Paper: <https://doi.org/10.1038/s41597-025-06167-2>
- Archivo histórico Open-Meteo: <https://open-meteo.com/en/docs/historical-weather-api>
- Sentinel-2 L2A (procedencia de las bandas): <https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a>
