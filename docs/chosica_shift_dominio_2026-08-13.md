# Chosica: cuánto se corre el dominio y qué haría falta para cerrarlo

> Complementa a [`decisiones_verificadas_2026-08-13.md`](./decisiones_verificadas_2026-08-13.md),
> que sigue siendo la fuente de verdad sobre el dataset y el entrenamiento. Este documento
> cubre **sólo** la transferencia a Chosica.
>
> Misma regla: nada acá está inferido de leer documentación. Cada número sale de abrir el
> archivo, leer el píxel o golpear la API, y se indica el método.
>
> Reproducible con `scripts/09_chosica_patches.py` → `10_chosica_domain_shift.py` →
> `11_chosica_dem_check.py` → `12_chosica_inference.py` → `13_adaptacion_dominio.py`.

---

## 0. El resultado en una línea

Chosica está **el doble de lejos del dominio de entrenamiento** que la peor de las cuatro
regiones no vistas donde el F1 ya cae por debajo del baseline trivial. El corrimiento
mediano es de **1.07 σ** contra 0.16–0.53 de esas regiones, con **8 de 14 canales a más de
1 σ** y **el 74.3 % de los píxeles de B12 fuera de ±3 σ** de lo que la red vio entrenando.
El mapa se produce igual, pero no es un producto de susceptibilidad: es la salida de un
modelo operando fuera de dominio, y se muestra rotulado como tal.

---

## 1. Los datos que se usaron, y por qué esos

| Elemento | Valor | Método |
|---|---|---|
| AOI | 12.8 × 12.8 km centrado en Lurigancho-Chosica (−11.9403, −76.6969) | anclado a la grilla nativa de S2, sin remuestrear las bandas de 10 m |
| CRS y extensión | EPSG:32718, E 308810–321610 / N 8673090–8685890 | `ventana_aoi()` sobre el COG de B04 |
| Patches | 100 de 128×128 sin solape (1280×1280 px) | `chosica/grid.tile_origins` |
| Imagen | `S2B_18LUM_20221206_0_L2A`, baseline 05.09 | elegida entre 20 candidatos pre-evento |
| Nubosidad del frame elegido | **0.0000** en el AOI y en los 100 patches | `features.frames.unusable_fraction` sobre SCL |
| DEM | Copernicus GLO-30 → 10 m por vecino más cercano | STAC `cop-dem-glo-30`, sin credenciales |
| Fecha de referencia del clima | 2023-03-14 | inicio de los huaicos del ciclón Yaku, ≥ 20 quebradas activadas |

La selección del frame **no** fue por cercanía en fecha, igual que en entrenamiento. De los
20 candidatos, 5 tienen la escena completamente inservible y el elegido es el único con
0.0000. Fracción inservible de los 20, ordenada:

```
0.0000  2022-12-06  <-- elegido      0.5482  2023-02-04      0.9897  2023-01-15
0.0037  2023-01-25                   0.5591  2022-12-26      0.9996  2023-03-11  <-- el más cercano
0.0586  2023-02-09                   0.6316  2023-01-10      1.0000  2022-12-16
0.0646  2023-01-30                   0.6753  2022-11-26      1.0000  2022-12-21
0.0926  2023-01-05                   0.8037  2022-12-01      1.0000  2022-12-31
0.1218  2023-03-01                   0.9074  2022-12-11      1.0000  2023-01-20
0.4162  2023-02-24                                           1.0000  2023-02-14
```

Tomar `time[pre]` a ciegas —o el frame más cercano al evento, 2023-03-11— habría metido una
escena **99.96 % nublada** como entrada del modelo.

---

## 2. Las cuatro trampas, resueltas con medición

### 2.1 El offset BOA: la regla "restar 1000 DN" NO aplica a esta fuente

El plan decía restar 1000 DN a toda adquisición posterior al 2022-01-25. Eso vale para el
L2A crudo de ESA, **no** para los COG que sirve Earth Search de Element84. Medido sobre el
mismo desierto de 2×2 km al oeste de Chosica (E 315000–317000, N 8678000–8680000), donde la
reflectancia es estable:

| baseline | `earthsearch:boa_offset_applied` | fecha | B04 mediana |
|---|---|---|---:|
| 03.01 | False | 2021-10-27 | 2522 |
| 03.01 | False | 2021-10-22 | 2430 |
| 05.11 | True | 2025-12-27 | 2448 |
| 05.11 | True | 2025-12-20 | 2432 |
| 05.11 | True | 2025-12-15 | 2448 |

**No hay brecha de 1000 DN entre baselines.** Ese proveedor ya restó el offset. Restarlo de
nuevo habría corrido el dominio 1000 DN **en la dirección contraria** a la que se quería
corregir, y como el error es un sesgo constante por banda no habría dado ningún síntoma
visible: sólo un mapa peor.

Implementado en `chosica/harmonize.offset_pending()`, que evalúa **dos condiciones
distintas**: que el producto tenga offset (lo dice la baseline ≥ 04.00) y que el proveedor
no lo haya restado ya (lo dice el metadato). Confundirlas es el error caro: un ítem de
baseline 03.01 llega con `offset_applied=False` porque no había nada que aplicar, y tratarlo
como pendiente le resta 1000 DN a un producto que nunca los tuvo. Ese bug estuvo escrito y
lo cazó el test `test_baseline_vieja_sin_aplicar_no_lleva_offset`.

### 2.2 Cómo remuestrear las bandas de 20 m: verificado en los `.nc`, no asumido

Medida la fracción de pares adyacentes idénticos en `italy_s2_4778.nc`:

```
banda   dup_x   dup_y     lectura
B02     0.014   0.012     nativa de 10 m
B08     0.006   0.005     nativa de 10 m
B05     0.006   0.007     nativa de 20 m -> NO está replicada
B11     0.004   0.003     nativa de 20 m -> NO está replicada
SCL     0.981   0.979     vecino más cercano
DEM     0.600   0.680     vecino más cercano (bloque de ~3 px)
```

Las seis bandas de 20 m tienen tan pocos duplicados como las de 10 m: Sen12Landslides las
llevó a la grilla fina con un interpolador **suave**, no replicándolas. De ahí que el
pipeline de Chosica use bilineal para las de 20 m y vecino más cercano sólo para SCL y DEM.
Replicar las de 20 m —el paralelo intuitivo con el DEM— habría metido un escalón de 2 px en
seis de los diez canales espectrales.

### 2.3 El DEM: el dato más fino no es el dato correcto

Hay un MDT de dron de 0.5 m (`RO-MDT-R2.tif`). La pregunta no es cuál DEM es más exacto,
sino cuál produce un canal de pendiente **dentro del dominio de entrenamiento**. Se
compararon tres reconstrucciones del mismo terreno sobre la misma grilla de 10 m.

Primero un dato que condiciona todo: **el 69.71 % del bounding box del MDT local es nodata**
(el vuelo cubre una franja, no el rectángulo). Sólo el 29.6 % de las celdas de 10 m quedan
enteramente cubiertas, y tras erosionar por el radio del estencil quedan 28 715 celdas
comparables (25.2 %). Sin ese filtro, promediar bloques a medio cubrir inventa mesetas y el
p50 de la pendiente sale 0.0°: la primera corrida dio exactamente eso.

Sobre esas 28 715 celdas, con la pendiente de train (lio) en media 16.89° y desvío 10.10°:

| Reconstrucción | media | p50 | p99 | máx | % > 45° | corrimiento |
|---|---:|---:|---:|---:|---:|---:|
| **A** CopDEM-30 → 10 m vecino (pipeline) | 22.27° | 26.58° | 42.11° | 50.88° | 0.24 % | **+0.533 σ** |
| **B** MDT 0.5 m → 10 m, posting real 10 m | 23.96° | 29.70° | 44.86° | 54.97° | 0.96 % | +0.700 σ |
| **C** MDT 0.5 m → 30 m → 10 m replicado | 22.53° | 27.69° | 42.21° | 50.62° | 0.19 % | +0.558 σ |

**Decisión: A, Copernicus GLO-30.** Tres razones medidas:

1. La diferencia entre A y B es de **0.17 σ** en el canal de pendiente, contra un
   corrimiento mediano de 1.07 σ en el conjunto. El DEM no es el problema.
2. B → C muestra que casi todo ese 0.17 σ viene del **posting**, no de la fuente: el mismo
   dato local degradado a 30 m da 22.53°, a 0.03 σ de CopDEM-30.
3. CopDEM-30 queda **validado contra el vuelo**: diferencia de elevación −0.49 m de media,
   desvío 5.10 m, p1 −13.1 m / p99 +12.2 m, y correlación de pendientes 0.936.

Además, el MDT local cubre 4.45 × 2.56 km de los 12.8 × 12.8 km del AOI: aunque se
prefiriera, no alcanza para el mapa.

### 2.4 Normalización

Siempre con `norm_lio.json` / `norm_official.json` de train. Recalcular sobre Chosica
dejaría todos los corrimientos en 0 **por construcción**: no es una mejora, es borrar el
diagnóstico. El módulo `chosica/domain_shift.py` recibe las estadísticas como argumento
justamente para que no exista la tentación.

---

## 3. El diagnóstico: cuánto se corre cada canal

Contra el train empírico del protocolo `lio` (los 14 canales; NDVI/NDMI se recalculan
porque `norm_*.json` guarda 0 y 1 a propósito para dejarlos en escala física).

| canal | train μ | train σ | Chosica μ | Chosica σ | **corrimiento** | σ ratio | % fuera de ±3σ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B12** | 1199.2 | 526.7 | 3026.4 | 476.7 | **+3.47 σ** | 0.91 | **74.3 %** |
| **NDVI** | 0.612 | 0.251 | 0.076 | 0.084 | **−2.14 σ** | 0.34 | 0.0 % |
| **B11** | 1985.6 | 627.8 | 3076.0 | 417.8 | **+1.74 σ** | 0.67 | 3.0 % |
| **DEM** | 548.8 | 488.3 | 1394.9 | 362.5 | **+1.73 σ** | 0.74 | 5.7 % |
| **NDMI** | 0.181 | 0.225 | −0.119 | 0.055 | **−1.33 σ** | 0.25 | 0.0 % |
| **B04** | 771.3 | 1061.0 | 2099.5 | 403.5 | **+1.25 σ** | 0.38 | 0.0 % |
| **slope** | 16.89 | 10.10 | 28.33 | 10.69 | **+1.13 σ** | 1.06 | 0.2 % |
| **B05** | 1302.8 | 990.3 | 2293.5 | 366.8 | **+1.00 σ** | 0.37 | 0.0 % |
| B03 | 863.5 | 1030.9 | 1767.0 | 323.6 | +0.88 σ | 0.31 | 0.0 % |
| B02 | 608.4 | 1075.7 | 1451.0 | 275.2 | +0.78 σ | 0.26 | 0.0 % |
| B8A | 3133.3 | 1190.0 | 2504.5 | 321.7 | −0.53 σ | 0.27 | 0.0 % |
| B08 | 3035.2 | 1237.6 | 2420.9 | 342.0 | −0.50 σ | 0.28 | 0.0 % |
| B07 | 2907.9 | 1197.3 | 2460.9 | 324.7 | −0.37 σ | 0.27 | 0.0 % |
| B06 | 2531.6 | 1091.0 | 2359.1 | 315.8 | −0.16 σ | 0.29 | 0.0 % |

**|corrimiento| mediano 1.07 σ · máximo 3.47 σ · 8 de 14 canales sobre 1 σ.**

Tres lecturas, y ninguna es "el modelo necesita más épocas":

- **B12 y B11 arriba, NDVI y NDMI abajo** es la firma de un desierto. Chosica es roca y
  arena descubiertas: el SWIR sube porque no hay agua que lo absorba y los índices de
  vegetación y humedad se desploman. El train está dominado por regiones vegetadas (Italia,
  Chimanimani, Nueva Zelanda). No es ruido de una escena: es otro tipo de superficie.
- **El σ ratio de 0.25–0.38** en casi todas las bandas dice algo distinto y peor: Chosica no
  sólo está corrida, es **mucho más homogénea** que el train. La red vio un rango ancho de
  entradas y acá recibe una franja angosta y desplazada de ese rango.
- **El DEM entra como elevación absoluta** y se corre 1.73 σ porque Chosica está a 1395 m y
  el train promedia 549 m. Es una debilidad de diseño del canal, no de Chosica: la
  susceptibilidad depende del relieve local, no de la altura sobre el nivel del mar.

### 3.1 La vara: ¿1.07 σ es mucho?

La comparación no es contra una intuición, es contra las cuatro regiones no vistas del
protocolo `lio`, donde el F1 medido cae a **0.0462 = 0.48× el baseline trivial**:

| región | patches | \|corrimiento\| mediano | máximo | canales > 1 σ |
|---|---:|---:|---:|---:|
| thrissur (monzón India) | 221 | 0.16 σ | 0.52 | 0 |
| kyrgyzstan2 (árido Asia Central) | 101 | 0.25 σ | 3.25 | 3 |
| hokkaido (templado Japón) | 150 | 0.51 σ | 0.98 | 0 |
| china | 54 | 0.53 σ | 2.73 | 2 |
| **CHOSICA** | **100** | **1.07 σ** | **3.47** | **8** |

Chosica está **2.0× más lejos** que la peor de ellas y tiene 8 canales fuera contra 3 como
máximo. La expectativa razonable no es el F1 0.192 del split oficial ni el 0.046 del
leave-region-out: es **peor que 0.046**, y es la razón por la que este documento no reporta
una métrica en Chosica sino un diagnóstico.

### 3.2 ¿A qué región de train se parece Chosica? A ninguna

Misma cuenta, pero contra cada inventario de train **por separado**, para saber si el
problema es de cobertura (se arregla con datos) o de fondo:

| inventario de train | patches | \|corrimiento\| mediano de Chosica | canales > 1 σ |
|---|---:|---:|---:|
| kyrgyzstan1 (árido, montaña) | 269 | **0.75 σ** | 3 |
| usa_alaska | 72 | 1.09 σ | 8 |
| hiroshima | 459 | 1.38 σ | 10 |
| **italy** | **2859** | **1.42 σ** | 10 |
| nepal | 6 | 1.45 σ | 8 |
| usa_puertorico | 47 | 1.64 σ | 9 |
| dominicamaria | 391 | 1.65 σ | 10 |
| chimanimani | 423 | 2.30 σ | 9 |

Dos cosas, y las dos importan para decidir:

1. **El análogo más cercano disponible sigue a 0.75 σ.** Kyrgyzstan1 es árido y montañoso,
   lo más parecido a la vertiente occidental andina que hay en el dataset, y aun así no
   cierra la brecha. Ninguno de los 16 inventarios de Sen12Landslides está en Sudamérica.
2. **La media de train la escribe Italia.** Con 2859 de ~4400 patches, italy pesa el 65 % del
   train y está a 1.42 σ de Chosica: la referencia contra la que se normaliza está anclada
   justo en la región **menos** parecida al destino.

### 3.3 El clima confirma el hallazgo de §7.2 del documento de decisiones

Los 100 patches del AOI caen en **una única celda de ERA5**. Las seis variables climáticas
son literalmente el mismo número para los 12.8 km (σ ratio = 0.000, no redondeado):

| canal | train μ | train σ | Chosica | corrimiento |
|---|---:|---:|---:|---:|
| soil_moisture_7_28 | 0.404 | 0.046 | 0.285 | −2.57 σ |
| rain_max_1h | 4.34 | 2.74 | 0.70 | −1.33 σ |
| rain72 | 21.64 | 11.75 | 6.20 | −1.31 σ |
| rain7d | 73.58 | 45.72 | 14.50 | −1.29 σ |
| soil_moisture_0_7 | 0.414 | 0.051 | 0.382 | −0.63 σ |
| rain24 | 3.22 | 4.43 | 2.20 | −0.23 σ |

**14.5 mm de lluvia en los 7 días previos** al evento que activó más de 20 quebradas y
destruyó viviendas en Chosica. El número no está mal calculado: está midiendo la celda
equivocada. Los huaicos de Chosica se generan por lluvia en la cuenca alta del Rímac y
Santa Eulalia, entre 2000 y 4000 m, y la celda de ERA5 de ~25 km centrada en Chosica
promedia desierto costero a 850 m donde no llueve. Es la misma conclusión del §7.2 —el
reanálisis no resuelve la escala del disparador— pero acá con un caso concreto y un número.

---

## 4. Inferencia: el mapa, con su rótulo

Cuatro corridas, cada una con el umbral elegido en **su** validación. Los pesos de `lio` son
la referencia honesta porque Chosica es región no vista; los de `official` se muestran para
contraste.

| protocolo / modelo | umbral | prob. media | p99 | **área marcada** | percentil de los puntos GEOCATMIN |
|---|---:|---:|---:|---:|---:|
| lio / A_sin_clima | 0.50 | 0.104 | 0.215 | **0.00 %** | 15 |
| lio / B_con_clima | 0.22 | 0.226 | 0.515 | **50.19 %** | 30 |
| official / A_sin_clima | 0.54 | 0.096 | 0.344 | 0.01 % | 29 |
| official / B_con_clima | 0.64 | 0.064 | 0.459 | 0.16 % | 46 |

Los dos modos de falla que predice el diagnóstico, medidos:

- **`lio/A` es inerte.** Su p99 (0.215) queda por debajo de su propio umbral (0.50): no marca
  un solo píxel en 1.64 millones. Un modelo que nunca dice "sí" no es conservador, es inútil.
- **`lio/B` es indiscriminado.** Con su umbral de validación (0.22, el más bajo de los
  cuatro) marca **la mitad del AOI**. Una alerta sobre el 50 % del territorio no es una
  alerta.

Y los cuatro modelos **no se ponen de acuerdo sobre dónde**: la correlación de Pearson entre
sus mapas de probabilidad va de **+0.30 a +0.58** sobre los 1.64 M de píxeles. Si el mapa
fuera una lectura del terreno, cuatro modelos entrenados sobre los mismos datos deberían
coincidir mucho más que eso.

### 4.1 El contraste con GEOCATMIN, y qué NO prueba

Dentro del AOI hay 243 registros de INGEMMET (227 peligros geológicos, 16 zonas críticas),
que incluyen las quebradas de Chosica por nombre: Pedregal, Quirio, La Ronda, California,
Los Cóndores, Mariscal Castilla, Libertad, La Cantuta.

Muestreando la probabilidad máxima en ±2 celdas de cada punto, el punto mediano cae en el
**percentil 15 al 46** de la distribución del AOI según el modelo. O sea: donde INGEMMET
registró peligro, tres de los cuatro modelos asignan **menos** probabilidad que a un píxel
cualquiera.

Esto es un contraste **descriptivo, no una métrica**, y hay dos razones por las que no
alcanza para condenar al modelo por sí solo:

1. **No es verdad de campo.** Son puntos de peligro *reportado*, sesgados hacia quebradas
   pobladas —donde hay gente que reporta y a quien proteger—, con coordenada aproximada. Una
   ladera inestable sin viviendas abajo no aparece.
2. **Inicio contra depósito.** El modelo fue entrenado con cicatrices de deslizamiento, que
   están en la ladera; GEOCATMIN registra el peligro donde impacta, que es el fondo de
   quebrada y el abanico aluvial. En la figura se ve exactamente eso: el modelo pinta las
   laderas y deja los talwegs en cero. Parte de la discrepancia es un desfase real de
   definición, no sólo error.

Lo que sí queda establecido: **sin inventario local de cicatrices no hay métrica**, y
construirlo —rasterizando cicatrices sobre imagen post-evento, con criterio declarado— es un
prerrequisito para cualquier afirmación cuantitativa sobre Chosica.

![mapa de Chosica](./figuras/chosica_mapa.png)
![corrimiento de dominio](./figuras/chosica_shift_dominio.png)

---

## 5. Qué haría falta para cerrar el shift

En Chosica no hay etiquetas, así que ahí ninguna opción se puede evaluar. Pero las cuatro
regiones de test de `lio` **son regiones no vistas con etiquetas**: son el laboratorio donde
medir qué recupera cada estrategia antes de gastar plata en etiquetar Chosica. Todo lo que
sigue está medido ahí, sobre los 526 patches de test y los pesos `lio/A_sin_clima`.

Se usa el modelo de sólo imagen a propósito: en `lio` el canal climático es prácticamente
una constante por región, y meterlo en un experimento de adaptación **por región**
confundiría la señal con un identificador de región.

### 5.1 Opción 1 — Normalización por región (coste cero, sin etiquetas)

Calcular media y desvío con los patches **sin etiquetar** de la propia región destino, en vez
de con los de train. Es exactamente lo que se puede hacer en Chosica hoy: los 100 patches ya
están en disco. El umbral se reelige en validación bajo cada estrategia.

| estrategia | umbral | F1 | razón vs baseline trivial | AP | razón AP |
|---|---:|---:|---:|---:|---:|
| **train** (lo que se hace hoy) | 0.50 | 0.0461 | 0.48× | 0.0648 | 1.27× |
| **por región** | 0.40 | **0.0866** | **0.89×** | **0.0771** | **1.51×** |
| por patch | 0.48 | 0.0589 | 0.61× | 0.0689 | 1.35× |

**+88 % de F1 y +19 % de AP, sin una sola etiqueta ni un minuto de GPU.** La normalización
por patch también ayuda pero rinde la mitad: tiene sentido, borra el contraste entre patches
de la misma región que sí es informativo.

**Tradeoff honesto:** aun así queda en **0.89× el baseline trivial**. Es una mejora grande y
gratis, pero **no alcanza**: el modelo sigue sin superar a predecir todo positivo.

### 5.2 Opción 2 — Fine-tuning con pocas etiquetas locales

Partir de los pesos entrenados y afinar 20 épocas con `k` patches etiquetados de la propia
región, evaluando siempre sobre los patches que **no** se usaron. Promedio de las 4 regiones,
3 semillas por punto:

| k etiquetas | AP | razón AP | F1 | razón F1 |
|---:|---:|---:|---:|---:|
| 0 | 0.0537 | 1.19× | 0.0234 | 0.30× |
| 5 | 0.0558 | 1.33× | 0.0817 | 1.28× |
| 10 | 0.0555 | 1.40× | 0.0857 | 1.32× |
| 25 | 0.0633 | 1.92× | 0.1036 | 1.95× |
| **50** | **0.0867** | **2.25×** | **0.1431** | **2.46×** |

Hay que leerla con cuidado, porque las dos columnas cuentan historias distintas:

- **Las primeras 5 etiquetas no mejoran el modelo, mejoran el umbral.** El F1 salta de 0.30×
  a 1.28× pero el AP —que no depende del umbral— casi no se mueve (0.0537 → 0.0558). Lo que
  compran esas 5 etiquetas es saber *dónde cortar*, no una red mejor. El F1 de esta tabla es
  además optimista: con `k` etiquetas, ese mismo puñado es lo único disponible para fijar el
  umbral, así que está elegido sobre los datos de ajuste. **El AP es la señal honesta.**
- **El modelo empieza a aprender de verdad en k = 25**, y a k = 50 el AP sube 61 % sobre el
  punto de partida. **La curva no llegó a plateau**: 50 etiquetas es un piso, no un techo.
- Por región el comportamiento es distinto y vale saberlo: `kyrgyzstan2` pasa de 1.39× a
  3.46× de AP, `china` de 0.84× a 2.53×, mientras `hokkaido` apenas se mueve (1.22× → 1.40×).
  Las regiones donde el modelo arrancaba peor son las que más ganan.

**Tradeoff honesto:** 50 patches de 128×128 a 10 m son **82 km²** de cicatrices delineadas a
mano sobre imagen post-evento. Es trabajo de días, no de meses, pero es trabajo humano
calificado, y hay que hacerlo igual: **sin inventario local no hay ninguna métrica en
Chosica**, ni para este modelo ni para el que lo reemplace.

### 5.3 Opción 3 — Reentrenar incluyendo inventarios de cordillera

Es la única que ataca la causa, y §3.2 dice por qué y cuánto costaría:

- **Ninguno de los 16 inventarios de Sen12Landslides está en Sudamérica.** El análogo más
  cercano que existe —`kyrgyzstan1`, árido y montañoso— sigue a **0.75 σ** de Chosica.
- **`italy` pesa 2859 de ~4400 patches del train (65 %) y está a 1.42 σ.** La referencia
  contra la que se normaliza está anclada en la región menos parecida al destino.

Eso abre dos sub-opciones con costos muy distintos:

- **3a — Rebalancear el train que ya existe** (submuestrear `italy`, ponderar `kyrgyzstan1`).
  Barato, un día de cómputo. Pero el techo está medido: aun con el mejor análogo disponible
  quedan 0.75 σ. Mueve la aguja, no cierra la brecha.
- **3b — Construir un inventario andino** (cicatrices de la vertiente occidental peruana,
  Rímac / Santa Eulalia / Huarochirí, con imagen pre y post). Es lo que cierra la brecha de
  verdad, y es un proyecto de meses con trabajo de campo y fotointerpretación.

### 5.4 Un arreglo de diseño que no necesita ningún dato nuevo

`DEM` entra como **elevación absoluta** y aporta 1.73 σ de corrimiento sólo porque Chosica
está a 1395 m y el train promedia 549 m. La susceptibilidad depende del relieve local, no de
la altura sobre el nivel del mar: reemplazar el canal por relieve relativo (elevación menos
la media del patch, o elevación normalizada dentro del patch) **elimina ese corrimiento por
construcción**, sin datos nuevos. Requiere reentrenar, y es una hipótesis, no una medición:
está listada acá como el experimento barato que sigue, no como un resultado.

### 5.5 La recomendación

**Hacer 1 y 2, en ese orden, y planificar 3b.** Se componen: la normalización por región es
gratis y sube el piso desde el que arranca el fine-tuning.

| # | Qué | Cuesta | Devuelve (medido) | Cuándo |
|---|---|---|---|---|
| 1 | Normalización por región | 0 | F1 ×1.88, AP ×1.19 — pero queda en 0.89× el baseline | ya |
| 2 | Inventario local + fine-tuning con 25–50 patches | días de fotointerpretación | AP de 1.19× a 2.25× del baseline, sin plateau | semanas |
| 3a | Rebalancear train fuera de `italy` | 1 día de GPU | techo medido en 0.75 σ | oportunista |
| 3b | Inventario andino propio | meses, trabajo de campo | lo único que cierra la brecha | plan a mediano plazo |
| — | DEM como relieve relativo | 1 reentrenamiento | −1.73 σ en un canal (**hipótesis**) | probar ya |

**Lo que no hay que hacer:** publicar el mapa de §4 como producto de susceptibilidad de
Chosica. Con `lio/A` marcando el 0.00 % del área, `lio/B` marcando el 50.19 %, correlaciones
entre modelos de +0.30 a +0.58 y los puntos de INGEMMET cayendo en el percentil 15–46, el
mapa no soporta ninguna decisión operativa. Lo que sí soporta —y es un resultado, no un
fracaso— es la afirmación cuantificada de que un modelo de susceptibilidad entrenado con
inventarios globales **no se transfiere a los Andes peruanos**, con el número exacto de
cuánto le falta y el precio de cada camino para cerrarlo.
