# Huaicos — resumen final del proyecto

> Todo lo que sigue está medido. Cada número tiene un script que lo reproduce y un archivo
> donde vive. Nada está inferido de leer documentación.
> Fecha: 2026-08-13 · 269 tests en pytest · TDD estricto.

---

## 0. Las cuatro preguntas, respondidas de frente

### ¿Podemos predecir un huaico antes de que suceda?

**No. Ni el cuándo ni el dónde, no de forma operativa.** Con precisión:

- **El cuándo: no, y no lo intentamos.** El único canal temporal es la lluvia antecedente
  de ERA5, a ~25 km. Medido: los 100 patches de Chosica caen en **una sola celda**, y esa
  celda reporta **14.5 mm en los 7 días** previos al evento que activó más de 20 quebradas.
  No está mal calculado: está midiendo la celda equivocada.
- **El dónde: parcialmente, y sólo donde el modelo ya vio.** En el split oficial ordena el
  terreno **3.24× mejor que el baseline trivial**. En regiones nunca vistas cae a
  **0.48×–1.81×** según el modelo. En Chosica no llega ni a eso.

### Entonces, ¿sirve?

**Como mapa de susceptibilidad de Chosica, no. Como resultado medido, sí, y bastante.**

El producto de este proyecto no es un mapa: es **la cuantificación de por qué el mapa no se
puede hacer todavía, y de cuánto costaría cada camino para poder hacerlo**. Eso es más útil
que un mapa bonito que nadie sabe que está mal — y en este caso habría estado mal, porque
lo medimos.

### ¿Hicimos algo con sentido?

Cuatro resultados que se sostienen solos:

1. **El hueco de rendimiento es la TAREA, no la implementación.** Cambiando una sola
   variable —frame pre-evento por post-evento— el mismo modelo pasa de **F1 0.19 a 0.56**.
   Con la imagen posterior igualamos el benchmark publicado usando **1 frame en vez de 15**.
2. **El modelo no transfiere a región nueva, y está calibrado cuánto.** Chosica se corre
   **1.07 σ** medianos contra 0.16–0.53 σ de las regiones no vistas donde el F1 ya cae por
   debajo del baseline trivial.
3. **El clima de reanálisis no lleva información local.** Con control emparejado, el **62 %**
   de los pares positivo/negativo tiene features climáticas **bit a bit idénticas**.
4. **Las opciones de adaptación están medidas, no opinadas.** Normalizar por región sube el
   F1 **+88 % gratis**; el fine-tuning necesita **25–50 etiquetas** para despegar.

### ¿Qué datos dieron los mejores resultados?

| | protocolo | canales | qué entra | F1 | razón vs trivial |
|---|---|---|---|---:|---:|
| **Mejor en absoluto** *(pero es detección, no predicción)* | official | 20 | frame **post**-evento + clima | **0.5585** | **9.40×** |
| **Mejor prediciendo** | official | 20 | frame **pre**-evento + clima | 0.1921 | 3.24× |
| **Mejor prediciendo en región no vista** | lio_rain | 20 | frame pre-evento + clima | 0.0620 | **1.81×** |

Los 20 canales del mejor modelo: 10 bandas Sentinel-2 (B02, B03, B04, B05, B06, B07, B08,
B8A, B11, B12) + DEM + pendiente + NDVI + NDMI + 6 climáticas de ERA5/ERA5-Land vía
Open-Meteo (rain24, rain72, rain7d, rain_max_1h, soil_moisture_0_7, soil_moisture_7_28).

---

## 1. Qué se construyó

```
src/huaicos/
├── dataset/     inventario, splits, protocolos, negativos, Dataset de PyTorch
├── features/    selección de frame por SCL, índices espectrales, pendiente, tensor
├── climate/     cliente Open-Meteo y ventanas antecedentes sin fuga temporal
├── models/      U-Net 2D (32/64/128/256, bottleneck 512)
├── training/    loss BCE+Dice, métricas, bucle con selección por AP
└── chosica/     armonización BOA, grillado del AOI, DEM, corrimiento de dominio
```

15 scripts numerados, de la ingesta al informe. **269 tests**, TDD estricto: test primero,
verlo fallar, después implementar. Dos bugs reales los cazó un test antes de llegar a un
resultado (el offset BOA invertido y la pendiente con nodata).

| script | qué hace |
|---|---|
| `01`–`03` | inventario, clima, caché de tensores pre-evento |
| `04` | ablación A vs B bajo los protocolos |
| `05`–`08` | figuras, negativos, entrenamiento con negativos, informe |
| `09`–`12` | Chosica: patches, corrimiento de dominio, chequeo de DEM, inferencia |
| `13` | adaptación de dominio medida en regiones no vistas |
| `14`–`15` | caché de control post-evento, consolidación de resultados |

---

## 2. Los datos: qué usamos y qué le encontramos

### 2.1 Sen12Landslides

13 628 patches de 128×128 a 10 m, 16 inventarios, Sentinel-1/2 + Copernicus DEM, 15 pasos
temporales por patch. Usamos la tarea `S12LS-LD` (4 988 patches anotados).

**Cinco cosas que el documento técnico daba por ciertas y no lo eran.** Todas verificadas
abriendo los `.nc`:

| afirmación | realidad medida |
|---|---|
| `MASK` es temporal | **Es estática**: los 15 pasos son idénticos en los 13 628 archivos |
| `center_lat`/`center_lon` son lat/lon | Son **UTM proyectadas**. Usarlas manda la consulta climática al Golfo de Guinea |
| `pre_post_dates` son conteos | Son **índices**. Validado en 5 399 de 5 417 patches (99.67 %) |
| el DEM es de 10 m | Es **WorldDEM-30 replicado**: 63 % de pares adyacentes idénticos en x, 70 % en y |
| las bandas de 20 m están replicadas | **No**: dup_x 0.002–0.007, igual que las de 10 m. Interpolador suave |

El bug del DEM producía bandas horizontales de hasta 60° en el canal de pendiente. Se
arregló declarando el posting verdadero (`dem_posting_m=30`), elegido midiendo cuatro
operadores sobre una rampa analítica de pendiente conocida — la intuición obvia ("usá 30 m
como paso") habría metido un sesgo de **−13°**.

### 2.2 Comparación con los datasets de referencia

| | Sen12Landslides | Landslide4Sense | CAS Landslide | Nuestro uso |
|---|---|---|---|---|
| Parche | 128², 10 m | 128², 10 m | variado | 128², 10 m |
| Entrada | 15 frames, pre **y post** | **sólo post-evento** | post-evento | **1 frame pre-evento** |
| % píxeles positivos | ~2.4 % | ≈2.5 % | — | 3.06 % |
| Tarea | detección (`LD` = *landslide detection*) | detección | detección | **predicción** |
| F1 publicado | 0.55–0.83 | 0.56–0.86 | — | **0.19** |

**El desbalance de clases no explica la diferencia**: L4S tiene ≈2.5 % de positivos y
nosotros 3.06 %, mismo parche y misma resolución. La diferencia es que en su imagen la
cicatriz está y en la nuestra todavía no ocurrió.

### 2.3 Datos locales de Chosica

| dato | qué aportó |
|---|---|
| Sentinel-2 L2A (Earth Search) | imagen del **2022-12-06**, 0.0000 de fracción inservible, elegida por SCL entre 20 candidatos |
| Copernicus GLO-30 | DEM, validado contra el vuelo: sesgo −0.49 m, σ 5.10 m, correlación de pendientes 0.936 |
| `RO-MDT-R2.tif` (dron, 0.5 m) | **descartado como entrada**; sirvió para validar el CopDEM. Tiene 69.71 % de nodata y cubre 4.45×2.56 km de los 12.8×12.8 |
| GEOCATMIN (INGEMMET) | 243 registros en el AOI (Pedregal, Quirio, La Ronda, California, Los Cóndores…). **Contraste visual, no verdad de campo** |
| `La Ronda.ecw` (ortofoto 3 cm) | **no se usó**: la red está entrenada a 10 m |
| Open-Meteo (ERA5/ERA5-Land) | 6 variables climáticas, sin credenciales |

---

## 3. Resultados completos

Todas las corridas, con la razón contra el **baseline trivial** (predecir todos los píxeles
como positivos, `F1 = 2p/(1+p)`), que es lo único que hace interpretables los números:

| protocolo | modelo | entrada | IoU | F1 | AP | % pos | F1 trivial | **razón F1** | razón AP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| official | B con clima | **post** | 0.3874 | 0.5585 | 0.5845 | 3.06 | 0.0594 | **9.40×** | 19.09× |
| official | A sin clima | **post** | 0.3722 | 0.5425 | 0.5557 | 3.06 | 0.0594 | **9.13×** | 18.15× |
| lio | A sin clima | **post** | 0.2021 | 0.3362 | 0.4066 | 5.09 | 0.0968 | **3.47×** | 7.99× |
| official | B con clima | pre | 0.1062 | 0.1921 | 0.1181 | 3.06 | 0.0594 | 3.24× | 3.86× |
| official | A sin clima | pre | 0.1013 | 0.1839 | 0.1145 | 3.06 | 0.0594 | 3.10× | 3.74× |
| lio_rain | B con clima | pre | 0.0320 | 0.0620 | 0.0285 | 1.74 | 0.0343 | 1.81× | 1.64× |
| lio | B con clima | pre | 0.0716 | 0.1337 | 0.0784 | 5.09 | 0.0969 | 1.38× | 1.54× |
| lio_rain | A sin clima | pre | 0.0199 | 0.0391 | 0.0201 | 1.74 | 0.0343 | 1.14× | 1.15× |
| lio | A sin clima | pre | 0.0236 | 0.0462 | 0.0649 | 5.09 | 0.0969 | **0.48×** | 1.27× |
| pn_lio | A sin clima | pre | 0.0103 | 0.0204 | 0.0553 | 2.33 | 0.0456 | 0.45× | 2.37× |
| pn_lio | B con clima | pre | 0.0070 | 0.0140 | 0.0722 | 2.33 | 0.0456 | 0.31× | 3.09× |

`official` = split publicado, train y test comparten región · `lio` = leave-inventory-out,
4 regiones nunca vistas · `lio_rain` = ídem sólo disparadores de lluvia · `pn_lio` = con
negativos. Reproducible: `python scripts/15_consolidar_resultados.py`.

### 3.1 El experimento de control: una sola variable

Caché `cache_post` **idéntica** a la de entrenamiento —misma cohorte de 5410, mismo orden,
mismos canales, misma máscara, mismo clima, mismos splits, misma red, misma semilla, 60
épocas— cambiando **sólo** qué frame entra.

```
máscaras idénticas:  5410/5410      nubosidad media:  0.0057 -> 0.0058
test official:  738 -> 739 patches  % positivos:  3.06 -> 3.06   (mismo baseline trivial)
```

```
                       IoU x3.65      F1 x2.91      AP x4.95
```

Y contra el benchmark publicado:

| modelo | frames | Prec | Rec | F1 | IoU | AP |
|---|---:|---:|---:|---:|---:|---:|
| U-ConvLSTM (ellos) | 15 | 0.55 | 0.73 | 0.63 | 0.46 | 0.67 |
| ConvGRU (ellos) | 15 | 0.53 | 0.67 | 0.59 | 0.42 | 0.61 |
| Unet3D (ellos) | 15 | 0.52 | 0.68 | 0.59 | 0.42 | 0.63 |
| U-TAE (ellos) | 15 | 0.41 | 0.86 | 0.55 | 0.38 | 0.69 |
| **U-Net 2D nuestra, post** | **1** | 0.54 | 0.58 | **0.56** | **0.39** | 0.58 |

**La implementación está sana.** Los 0.19 son el precio de mirar antes, no un modelo roto.

### 3.2 ¿El clima aporta?

En el split oficial, **no distinguible del ruido**: B − A = +0.008 F1 con una sola semilla.
En regiones no vistas **sí, y bastante**: 0.48× → 1.38× (`lio`) y 1.14× → 1.81× (`lio_rain`).

La explicación honesta de por qué: con control emparejado el clima **no lleva información
local** (62 % de pares bit a bit idénticos). Lo que aporta en `lio` es más probablemente un
**prior de región** que una relación física — y eso hay que decirlo, no venderlo como señal.

---

## 4. Decisiones tomadas, y por qué

| # | Decisión | Por qué, con el número |
|---|---|---|
| 1 | Entrenar con **1 frame pre-evento**, no con la serie | Es la única formulación que sirve para prevenir. Un mapa que necesita la foto del huaico ya ocurrido no previene nada |
| 2 | Correr **dos protocolos** (oficial + leave-inventory-out) | El split oficial reparte al azar **dentro** de cada inventario: train y test comparten las 13 regiones. Sin `lio` el número está inflado por autocorrelación espacial |
| 3 | Comparar siempre contra el **baseline trivial** | Un F1 de 0.18 y uno de 0.05 parecen igual de malos: son 3.10× y 0.48× la misma vara |
| 4 | Elegir el frame por **SCL**, no por cercanía a la fecha | En Chosica, el frame más cercano al evento está **99.96 % nublado** |
| 5 | Pendiente con `dem_posting_m=30` | El DEM es WorldDEM-30 replicado. Sin declararlo, bandas horizontales de hasta 60° |
| 6 | **No** restar 1000 DN a Sentinel-2 de Earth Search | Medido sobre el mismo desierto: baseline 03.01 da B04 mediana 2522/2430, baseline 05.11 da 2448/2432/2448. Ese proveedor **ya restó el offset** |
| 7 | DEM de Chosica: **Copernicus GLO-30**, no el dron de 0.5 m | La diferencia en el canal de pendiente es 0.17 σ contra 1.07 σ del conjunto. El DEM no es el problema |
| 8 | Normalizar **siempre** con estadísticas de train | Recalcular sobre Chosica pone todos los corrimientos en 0 por construcción: borra el diagnóstico |
| 9 | Negativos emparejados por región y fecha | Darles un día tranquilo cualquiera haría que el clima separase las clases trivialmente |
| 10 | Open-Meteo en vez de Google Earth Engine | GEE exige registrar un proyecto de Google Cloud desde el navegador: acción humana, no automatizable |

---

## 5. El caso Chosica

AOI de 12.8 × 12.8 km, 100 patches, imagen del 2022-12-06 sin nubes, fecha de referencia
2023-03-14 (ciclón Yaku).

**El corrimiento de dominio, canal por canal:**

| canal | corrimiento | nota |
|---|---:|---|
| B12 | **+3.47 σ** | el **74.3 %** de los píxeles fuera de ±3 σ del train |
| NDVI | −2.14 σ | desierto contra train vegetado |
| B11 | +1.74 σ | SWIR alto: roca y arena descubiertas |
| DEM | +1.73 σ | 1395 m contra 549 m del train |
| NDMI | −1.33 σ | |
| B04, slope, B05 | +1.25 / +1.13 / +1.00 σ | |

**Mediano 1.07 σ · 8 de 14 canales sobre 1 σ.** La vara:

| región | corrimiento mediano | canales > 1 σ |
|---|---:|---:|
| thrissur | 0.16 σ | 0 |
| kyrgyzstan2 | 0.25 σ | 3 |
| hokkaido | 0.51 σ | 0 |
| china | 0.53 σ | 2 |
| **CHOSICA** | **1.07 σ** | **8** |

Esas cuatro son las regiones no vistas donde el F1 ya cae a 0.48× el baseline. **Chosica
está el doble de lejos que la peor de ellas.**

**El mapa, en consecuencia:**

| modelo | umbral | área marcada | percentil de los puntos GEOCATMIN |
|---|---:|---:|---:|
| lio / A | 0.50 | **0.00 %** | 15 |
| lio / B | 0.22 | **50.19 %** | 30 |
| official / A | 0.54 | 0.01 % | 29 |
| official / B | 0.64 | 0.16 % | 46 |

`lio/A` no marca un solo píxel en 1.64 millones; `lio/B` marca la mitad del AOI. Los cuatro
mapas correlacionan entre **+0.30 y +0.58**. **No es un producto publicable.**

**Y las opciones de adaptación, medidas en las regiones no vistas (que sí tienen etiquetas):**

| opción | costo | devuelve |
|---|---|---|
| Normalización por región | **0**, sin etiquetas | F1 0.046 → **0.087** (+88 %), AP +19 %. Queda en 0.89× el baseline |
| Fine-tuning, 25–50 etiquetas | días de fotointerpretación | AP de 1.19× a **2.25×**, **sin plateau** |
| Rebalancear train fuera de `italy` | 1 día de GPU | techo medido en 0.75 σ |
| Inventario andino propio | meses | lo único que cierra la brecha |

Dato fino que importa: **las primeras 5 etiquetas no mejoran el modelo, mejoran el umbral**
(el F1 salta de 0.30× a 1.28× pero el AP casi no se mueve). El modelo aprende recién en k=25.

---

## 6. Trabajo futuro

### 6.1 PerúSAT-1: sirve, pero no para lo que parece

[PerúSAT-1](https://es.wikipedia.org/wiki/PeruSat-1) (CONIDA, Airbus, 2016): **0.70 m
pancromático, 2.8 m multiespectral**, barrido de **14.5 km**, órbita 704–719 km.

La intuición es "más resolución, mejor modelo". La evidencia dice otra cosa:

| | Sentinel-2 (lo que usamos) | PerúSAT-1 |
|---|---|---|
| Resolución | 10 m | **2.8 m** (12.7× más píxeles por área) |
| Bandas | **10**: B02–B12, incluidas **B11 y B12 (SWIR)** y 4 de borde rojo | **4**: azul, verde, rojo, NIR |
| Archivo | global, sistemático, **abierto** | **por pedido**, vía CONIDA |
| Barrido | 290 km | **14.5 km** — apenas más que nuestro AOI de 12.8 km |
| Serie temporal | ~5 días desde 2015, gratis | tasking, sin archivo denso |

**Lo que se perdería es exactamente lo que más pesa.** B12 es el canal con mayor corrimiento
de dominio (+3.47 σ) y el SWIR es lo que separa suelo desnudo de vegetación: NDMI depende de
B11. PerúSAT-1 **no tiene ninguna de las dos**. Además, los pesos entrenados están hechos
para 10 m y 10 bandas: no se transfieren.

Y hay una medición nuestra que apunta en la misma dirección: bajar el DEM de 30 m a 0.5 m
movió el canal de pendiente **0.17 σ**, contra 1.07 σ de corrimiento total. **La resolución
no era el cuello de botella.**

**Dónde SÍ sirve PerúSAT-1, y mucho: como instrumento de etiquetado.** El cuello de botella
medido es el inventario local — 25–50 patches con cicatrices delineadas. A 0.70 m se puede
delinear una cicatriz de huaico en las quebradas de Chosica con confianza; a 10 m no.
Ese es su lugar: **no como entrada del modelo, sino como la fuente de la verdad de campo**
que hoy no existe.

### 6.2 El resto de la agenda, en orden de relación costo/beneficio

| # | Qué | Costo | Por qué, con el número |
|---|---|---|---|
| 1 | **DEM como relieve relativo** en vez de elevación absoluta | 1 reentrenamiento | Elimina 1.73 σ de corrimiento **por construcción**. Es una hipótesis, no una medición |
| 2 | **Normalización por región** en producción | 0 | +88 % de F1 medido, sin etiquetas |
| 3 | **Inventario local de cicatrices** (con PerúSAT-1) | días–semanas | Sin él **no hay ninguna métrica** en Chosica, ni para este modelo ni para su reemplazo |
| 4 | **Fine-tuning** con ese inventario | horas de GPU | AP 1.19× → 2.25×, sin plateau a k=50 |
| 5 | **Lluvia sub-grilla**: pluviómetros SENAMHI de la cuenca alta, IMERG a 11 km | semanas | ERA5 a 25 km reporta 14.5 mm antes de Yaku. El disparador ocurre entre 2000 y 4000 m, no en Chosica a 850 m |
| 6 | **Modelo espacio-temporal** (ConvLSTM) sobre la serie pre-evento | días | Nuestra U-Net 2D usa 1 frame; ellos ganan 0.07 F1 con 15. Es la mejora de arquitectura más obvia que queda |
| 7 | **Inventario andino** | meses | Ningún inventario de Sen12Landslides está en Sudamérica; el análogo más cercano (kyrgyzstan1) sigue a 0.75 σ |

---

## 7. Qué decir en la presentación

**El titular.** No es "¿el clima aporta?" (B ≈ A en el split oficial, dentro del ruido). Es:

> Un modelo de susceptibilidad entrenado con inventarios globales **no se transfiere a los
> Andes peruanos**, y lo cuantificamos: Chosica está a 1.07 σ del dominio de entrenamiento,
> el doble que la peor región donde ya sabíamos que falla.

**La defensa de las métricas**, si preguntan por el 0.19 contra el 0.63 del paper:

> Con la misma red, los mismos datos y la misma semilla, cambiando **sólo** si la imagen es
> anterior o posterior al evento, el F1 pasa de **0.19 a 0.56**, y con la posterior igualamos
> el benchmark usando 1 frame en vez de 15. No es implementación: su tarea es **detectar**
> una cicatriz que ya está — lo dice el nombre de su subconjunto, `LD` = *landslide
> detection*, y su loader pasa los 15 frames sin filtrar. La nuestra es **anticiparla**.

**Lo que no hay que hacer:** presentar el mapa de Chosica como producto de susceptibilidad.
Presentarlo como lo que es —la salida de un modelo fuera de dominio, con el corrimiento
medido al lado— es honesto y es más interesante.

**El cierre:**

> El resultado de este proyecto no es un mapa. Es la medición de qué falta para poder
> hacerlo: 25–50 cicatrices etiquetadas localmente, lluvia sub-grilla de la cuenca alta, y
> un inventario andino. Con eso hay proyecto; sin eso, hay un mapa que nadie puede
> verificar.

---

## Índice de documentos

| documento | contenido |
|---|---|
| [`decisiones_verificadas_2026-08-13.md`](./decisiones_verificadas_2026-08-13.md) | fuente de verdad del dataset y el entrenamiento |
| [`por_que_las_metricas_son_bajas.md`](./por_que_las_metricas_son_bajas.md) | comparación con la literatura y experimento de control |
| [`chosica_shift_dominio_2026-08-13.md`](./chosica_shift_dominio_2026-08-13.md) | corrimiento de dominio, inferencia y adaptación |
| `data/results/resultados_todos.csv` | todas las corridas consolidadas |
| `docs/figuras/chosica_mapa.png` · `chosica_shift_dominio.png` | figuras |
