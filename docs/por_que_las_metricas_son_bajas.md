# Por qué nuestro IoU es 0.10 y el del paper 0.42

> Tres preguntas concretas: ¿es normal un IoU tan bajo?, ¿cómo entrenamos nosotros
> exactamente?, ¿y qué entrenaron ellos? Las tres tienen respuesta verificable, y ninguna
> requiere creerle a nadie: el código del paper está en GitHub y se lee en 5 minutos.
>
> Verificado el 2026-08-13 contra `PaulH97/Sen12Landslides@main` y contra los papers de
> referencia leídos en texto completo.

---

## 1. La respuesta corta

**No estamos resolviendo el mismo problema que ellos.** Ellos ven la cicatriz en la imagen
de entrada y la dibujan; nosotros miramos el terreno **antes** de que pase nada e intentamos
decir dónde va a fallar. Sus modelos hacen **detección**, los nuestros **predicción**.

No es una interpretación: es el nombre que le pusieron ellos al subconjunto que usamos.

```
S12LS-LD  =  "supervised landslide detection"
```

Y está en su código, no en su prosa. Su loader (`src/data/datasets.py`) recibe los 15 pasos
temporales y **no filtra por `pre_post_dates` en ningún lado**:

```python
class Sen12Landslides(Dataset):
    def __init__(self, ...):
        self.exclude_vars = {"MASK", "DEM", "SCL", "spatial_ref"}   # <- ningún filtro temporal

    def _extract_image(self, ds):
        ds_img = ds.drop_vars(self.exclude_vars, errors="ignore")
        bands  = [ds_img[var] for var in ds_img.data_vars]
        img    = xr.concat(bands, dim="bands").transpose("time", "bands", "y", "x")
        return torch.from_numpy(img.values.astype("float32")), dates   # [T=15, C, H, W]
```

Su config lo confirma (`configs/dataset/sen12ls_s2.yaml`):

```yaml
timeseries_len: 15
num_channels: 11   # 10 bandas S2 + DEM
```

Los 15 frames entran. Entre ellos están los **posteriores al evento, con la cicatriz
visible**. El modelo tiene la respuesta en la entrada: su trabajo es delinearla, no
anticiparla. Por eso sus arquitecturas son espacio-temporales (ConvGRU, U-ConvLSTM, 3D-UNet,
U-TAE): están para detectar el **cambio** entre el antes y el después.

---

## 2. Cómo entrenamos nosotros (corrigiendo una confusión importante)

**No entrenamos con el antes y validamos con el después.** Esa partición no existe en
nuestro pipeline. El "antes" y el "después" no separan train de validación: separan la
**entrada** de la **etiqueta**.

```
  patch .nc  =  15 frames  +  1 máscara estática

         frame 0 ........ frame 8 | EVENTO | frame 9 ........ frame 14
                             ^                    ^
                             |                    |
          ENTRADA: 1 frame   |                    |  de acá salió la etiqueta
          pre-evento, el     |                    |  (la dibujaron los autores
          más limpio por SCL |                    |   sobre la imagen post)
                             |                    |
                        [ NOSOTROS  ]        [ NUNCA lo vemos ]
                        [ USAMOS    ]        [ ni en train ni en val ni en test ]
```

En código, `scripts/03_build_cache.py`:

```python
frame, cloud_frac = select_pre_event_frame(scl, pre_index=int(pre_index))  # frame <= pre_index
tensor, mask      = build_spatial_tensor(path, frame_index=frame)          # 14 canales de ESE frame
```

y la máscara, en `features/tensor.py`:

```python
mask = (ds["MASK"].isel(time=0).transpose("y", "x").values > 0).astype(np.uint8)
```

La máscara es **estática** —verificado: los 15 pasos son idénticos en los 13 628 archivos—,
así que no hay fuga temporal posible por la etiqueta. Y el frame post-evento no entra a la
red **en ningún split**.

Train, validación y test se separan **por patch (espacialmente)**, no por tiempo:

| protocolo | cómo parte | para qué |
|---|---|---|
| `official` | split publicado, al azar dentro de cada inventario | comparable con el benchmark |
| `lio` | por inventario: regiones enteras fuera de train | proxy de Chosica |

Los tres conjuntos usan exactamente el mismo tipo de entrada: **un frame pre-evento**. Lo
que cambia entre protocolos es **qué patches** caen en cada lado, nunca **qué frame**.

**Consecuencia:** la tarea que resolvemos es estrictamente más difícil que la de ellos, y no
por elección estética. Es la única formulación que sirve para Chosica: un mapa que necesita
la foto del huaico ya ocurrido para dibujarlo no previene nada.

---

## 3. Qué reporta la literatura, y por qué sus números son más altos

Todas las cifras siguientes salen de leer los papers, no de resúmenes.

### 3.1 Con la cicatriz en la entrada (detección)

| Trabajo | Entrada | Parche | % píxeles positivos | F1 | IoU |
|---|---|---|---:|---:|---:|
| **Sen12Landslides**, Table 4 (etiquetas refinadas) | 15 frames, pre **y post** | 128², 10 m | — | **0.72–0.83** | n/r |
| Sen12Landslides, tarjeta HF (S2+DEM) | 15 frames, pre **y post** | 128², 10 m | ~2.4 % | 0.55–0.63 | 0.38–0.46 |
| **Landslide4Sense**, 11 baselines | **sólo post-evento** | 128², 10 m | **≈2.5 %** | 0.56–0.72 | n/r |
| Landslide4Sense, mejores posteriores (ResU-Net, UNet++, ConvNeXt V2) | sólo post-evento | 128², 10 m | ≈2.5 % | 0.73–0.86 | 0.61 (mIoU) |

Fijate en la columna de balance de clases: **Landslide4Sense tiene ≈2.5 % de píxeles
positivos y nosotros 3.06 %**. Mismo tamaño de parche, misma resolución, mismo desbalance.
La diferencia de F1 (0.72 vs 0.18) **no** la explica el desbalance. La explica que en su
imagen la cicatriz está y en la nuestra todavía no ocurrió.

### 3.2 Detección en regiones NO vistas

Y acá está el dato que más importa, porque es su propio experimento: **el paper de
Sen12Landslides sí hizo leave-one-cluster-out** (Table 6, 3D-UNet sobre S2).

| clúster excluido | Precision | Recall | **F1** |
|---|---:|---:|---:|
| Oceanía (Nueva Zelanda) | 0.74 | 0.52 | **0.52** |
| América (Alaska, Puerto Rico, Dominica) | 0.62 | 0.53 | **0.54** |
| Europa (Italia) | 0.58 | 0.54 | **0.55** |
| Asia Central (China, Japón, Kirguistán) | 0.80 | 0.54 | **0.56** |
| Sudeste Asiático (Filipinas, Indonesia, India, Nepal) | 0.85 | 0.57 | **0.61** |
| África (Zimbabue) | 0.68 | 0.71 | **0.70** |

Comparando como por como —el mismo 3D-UNet da F1 0.80 en el split estratificado y 0.52–0.70
en clúster excluido—, detectar en región no vista les cuesta entre **12 % y 35 %** relativo.

Nuestra caída equivalente, medida con la razón contra el baseline trivial (que es lo único
comparable, porque la tasa de positivos cambia de 3.06 % a 5.09 % entre protocolos):

| modelo | official (in-region) | lio (región no vista) | caída |
|---|---:|---:|---:|
| A sin clima | 3.10× | 0.48× | **−85 %** |
| B con clima | 3.24× | 1.38× | **−57 %** |

El modelo B pierde el 57 %: más que el 12–35 % de ellos, pero del mismo orden. El A se cae a
pedazos. Y ellos parten de mucho más arriba porque su tarea es más fácil.

Dos advertencias metodológicas sobre esa tabla, que hay que decir si se muestra:

1. **Filtran el test.** Textual: *"removing 80% of the non-annotated patches in the test set…
   ensured that the metrics more accurately reflected the model's performance on the relevant
   annotated areas"*. Sacar el 80 % de los negativos del test **sube el F1** por construcción,
   porque F1 depende de la tasa de positivos. Nuestro test no está filtrado así.
2. **Sus clústeres son continentales, los nuestros son inventarios.** "Europa" es sólo Italia.

### 3.3 Transferencia entre regiones, en otros trabajos

| Trabajo | En región | Región no vista | Caída |
|---|---:|---:|---:|
| YOLOv5 deslizamientos antiguos (Wanzhou → Zigui) | F1 0.96 | **F1 0.62** | −35 % |
| Sen12Landslides LOCO (arriba) | F1 0.83 | 0.52–0.70 | −16 a −37 % |

O sea: **que el rendimiento se derrumbe al cambiar de región es lo normal en esta
literatura, no una anomalía nuestra.** Lo que es nuestro es la magnitud, y la magnitud está
explicada por el punto 1: partimos de un F1 mucho más bajo porque la tarea es más dura.

### 3.4 Estamos entre dos literaturas, y nos evaluamos con la métrica más dura de las dos

Hay dos comunidades y usan protocolos incompatibles:

| | detección de deslizamientos | susceptibilidad (LSM) |
|---|---|---|
| **qué predice** | dónde está la cicatriz que ya existe | dónde es probable que falle |
| **entrada** | imagen post-evento (o par pre/post) | pendiente, litología, uso de suelo, distancia a fallas… |
| **unidad** | píxel, sobre el raster completo | **punto**, con muestreo balanceado 1:1 |
| **métrica** | F1 / IoU de la clase positiva | **AUC-ROC**, 0.80–0.95 típico |

Nuestra formulación tiene el **problema de la derecha** (predecir antes) y se evalúa con la
**métrica de la izquierda** (píxel a píxel sobre el raster entero, sin balancear). Es la
combinación más dura posible, y por eso ningún número de ninguna de las dos tablas es
directamente comparable con el nuestro.

Un AUC de 0.85 en LSM se calcula sobre un muestreo con 50 % de positivos. Nuestro raster
tiene 3.06 %. Con ese desbalance, el F1 y el IoU se hunden aunque el ordenamiento de riesgo
sea idéntico — por eso reportamos también **AP** (average precision), que sí es comparable
contra su propio baseline: **AP 0.1181 con tasa de positivos 0.0306 = 3.86×**.

En la literatura que revisé no encontré ningún trabajo que haga segmentación píxel a píxel
de deslizamientos **desde imagen sólo pre-evento**. Los que dicen "predicción" en el título
usan pares pre/post o factores condicionantes tabulares. No afirmo que no exista; afirmo que
no lo encontré, y que eso hace que **no haya una vara publicada contra la cual medirnos**.

### 3.5 La trampa de la métrica: mIoU no es IoU

Buena parte de los números altísimos que circulan (mIoU 0.76, 0.82, incluso 0.97) son
**mIoU: el promedio del IoU de la clase deslizamiento y el de la clase fondo**. Con 2.5 % de
píxeles positivos, el IoU del fondo ronda 0.97, así que

```
mIoU ≈ (0.97 + IoU_deslizamiento) / 2
```

Un IoU de deslizamiento de 0.39 se publica como mIoU 0.68. Se ve en el mismo paper que
reporta ambos: *landslide IoU 0.3381 → 0.3934* junto a *mean IoU 0.6405 → 0.6680*.

**Nosotros reportamos IoU de la clase positiva solamente**, que es lo que recomienda la
propia tarjeta del dataset. Nuestro 0.10 comparado con un mIoU publicado de 0.68 es una
comparación inválida; el número comparable de ese trabajo es 0.39.

---

## 4. Nuestros números, puestos en la vara correcta

El error de lectura es comparar 0.184 contra 0.63 y concluir "está mal". La comparación que
importa es contra el **baseline trivial**: predecir que TODOS los píxeles son deslizamiento.
Con una tasa de positivos `p`, ese baseline da `F1 = 2p/(1+p)`.

| protocolo | % positivos | F1 trivial | F1 nuestro | **razón** |
|---|---:|---:|---:|---:|
| official / A sin clima | 3.06 % | 0.0594 | 0.1839 | **3.10×** |
| official / B con clima | 3.06 % | 0.0594 | 0.1921 | **3.24×** |
| lio / A sin clima | 5.09 % | 0.0969 | 0.0462 | **0.48×** |
| lio / B con clima | 5.09 % | 0.0969 | 0.1337 | **1.38×** |

En el split oficial el modelo es **3.2 veces mejor que la única alternativa que no requiere
modelo**. Eso no es ruido: es señal. Que suene bajo es un problema de a qué lo comparás.

---

## 5. El experimento de control: una sola variable

Todo lo anterior es argumento. Esto es medición.

Se construyó `data/derived/cache_post`: **idéntica** a la caché de entrenamiento —misma
cohorte de 5410 patches, mismo orden de filas, mismos 14 canales, misma máscara, mismo
clima, mismos splits, misma arquitectura, misma loss, misma semilla, mismas 60 épocas— con
**un solo cambio**: el frame que entra a la red es el **post-evento** en vez del pre-evento.

Controles de que la comparación es limpia:

```
mismo orden de patch_id:            True  (5410/5410)
máscaras idénticas a la caché pre:  True  (5410/5410)
nubosidad media:  pre 0.0057  ->  post 0.0058    (no es un confundidor)
descartados por nubes (>0.30):  18  ->  18
frame usado (mediana):  pre 5  ->  post 9

               patches            % positivos
protocolo      pre     post       pre     post
official/test  738     739        3.06    3.06     <- el baseline trivial es el MISMO
lio/test       526     527        5.09    5.09
```

Las diferencias de uno o dos patches son los que cruzan el umbral de nubes en un frame y no
en el otro. La tasa de positivos coincide hasta el segundo decimal, así que **el baseline
trivial es idéntico y los F1 son directamente comparables**.

Con eso, la diferencia entre las dos corridas mide **exactamente** cuánto del rendimiento
viene de la tarea y cuánto de nuestra implementación.

### 5.1 Resultado

Split oficial, 60 épocas, todo lo demás idéntico:

| corrida | entrada | IoU | F1 | Precision | Recall | AP | razón F1 vs trivial |
|---|---|---:|---:|---:|---:|---:|---:|
| official / A sin clima | pre-evento | 0.1013 | 0.1839 | 0.148 | 0.244 | 0.1145 | 3.10× |
| **official / A sin clima** | **post-evento** | **0.3722** | **0.5425** | 0.520 | 0.567 | **0.5557** | **9.13×** |
| official / B con clima | pre-evento | 0.1062 | 0.1921 | 0.153 | 0.258 | 0.1181 | 3.24× |
| **official / B con clima** | **post-evento** | **0.3874** | **0.5585** | 0.539 | 0.579 | **0.5845** | **9.40×** |

Cambiando **sólo qué frame entra**, el mismo modelo pasa de F1 0.192 a **0.559**:

```
IoU  x3.65      F1  x2.91      AP  x4.95
```

**El 100 % del hueco lo explica la tarea.** No es la arquitectura, ni la loss, ni las
épocas, ni el desbalance, ni un bug: es que la cicatriz esté o no esté en la imagen.

### 5.2 Y contra el benchmark publicado, empatamos con una fracción de la entrada

Puesto al lado de sus cuatro modelos espacio-temporales (tarjeta HF, S2 + DEM, binario):

| modelo | frames de entrada | Precision | Recall | F1 | IoU | AP |
|---|---:|---:|---:|---:|---:|---:|
| U-ConvLSTM (ellos) | 15 | 0.55 | 0.73 | 0.63 | 0.46 | 0.67 |
| ConvGRU (ellos) | 15 | 0.53 | 0.67 | 0.59 | 0.42 | 0.61 |
| Unet3D (ellos) | 15 | 0.52 | 0.68 | 0.59 | 0.42 | 0.63 |
| U-TAE (ellos) | 15 | 0.41 | 0.86 | 0.55 | 0.38 | 0.69 |
| **U-Net 2D nuestra, post-evento** | **1** | **0.54** | **0.58** | **0.56** | **0.39** | **0.58** |
| U-Net 2D nuestra, pre-evento | 1 | 0.15 | 0.26 | 0.19 | 0.11 | 0.12 |

Nuestra U-Net 2D de un solo frame queda **dentro del rango del benchmark** —por encima de
U-TAE en F1 e IoU, 11 % por debajo del mejor de los cuatro— usando **1 imagen en vez de 15**
y sin ningún módulo temporal.

Eso cierra la pregunta: **la implementación está sana**. Los 0.19 no son un modelo mal
entrenado; son el precio de mirar el terreno antes en vez de después.

### 5.3 El control también corre en regiones no vistas

Mismo experimento bajo `lio` (leave-inventory-out, 4 regiones nunca vistas):

| corrida | entrada | IoU | F1 | AP | razón F1 vs trivial |
|---|---|---:|---:|---:|---:|
| lio / A sin clima | pre-evento | 0.0236 | 0.0462 | 0.0649 | 0.48× |
| **lio / A sin clima** | **post-evento** | **0.2021** | **0.3362** | **0.4066** | **3.47×** |

El mismo modelo, en las mismas regiones que nunca vio, pasa de **0.48× a 3.47×** el baseline
trivial: **×7.3**. Detectar en región no vista funciona; predecir en región no vista, no.

Su Table 6 da 0.52–0.70 detectando en clúster excluido, contra nuestro 0.336. La brecha es
esperable y se explica sin misterio: ellos usan 15 frames y un modelo espacio-temporal
contra nuestro único frame y una U-Net 2D, y además **filtran el 80 % de los patches no
anotados del test**, lo que sube el F1 por construcción. Nuestro test no está filtrado.

### 5.4 Cómo decirlo en la presentación

Sin el control, la lectura del jurado es "les dio 0.18 contra 0.63, algo hicieron mal". Con
el control, la frase es otra y es defendible:

> Con la misma red, los mismos datos y la misma semilla, cambiando **sólo** si la imagen es
> anterior o posterior al evento, el F1 pasa de **0.19 a 0.56**. Con la imagen posterior
> igualamos el benchmark publicado usando 1 frame en vez de 15. La diferencia no es de
> implementación: es que ellos **detectan** una cicatriz que ya está y nosotros intentamos
> **anticiparla**. Nuestro 0.19 es 3.24× el baseline trivial en una tarea para la que no
> encontramos vara publicada.

Y el corolario honesto, que es el resultado del proyecto:

> Esa tarea más difícil es la única que sirve para Chosica. Un mapa que necesita la foto del
> huaico ya ocurrido no previene nada.
