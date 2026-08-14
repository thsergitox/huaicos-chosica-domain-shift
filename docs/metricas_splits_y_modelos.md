# Métricas, splits y decisiones del modelo: guía para la exposición

## 1. Qué problema resolvimos

El objetivo experimental no fue afirmar que ya podemos emitir una alerta operativa en
Chosica. Fue medir, bajo una comparación controlada, si añadir clima antecedente cambia
la segmentación espacial y cuánto se pierde al llevar el modelo a regiones no vistas.

Eso es una **ablación controlada**:

| Modelo | Entrada | Qué cambia |
|---|---|---|
| A | 14 canales espaciales | referencia sin clima |
| B | los mismos 14 + 6 variables climáticas | sólo se agrega clima |

Ambos comparten U-Net 2D, loss, semilla, épocas, normalización, augmentations y split.
Así, la diferencia A→B se puede atribuir al bloque climático y no a una arquitectura
distinta.

No significa que el proyecto no quiera predecir zonas futuras. Significa que la
predicción preventiva sólo se puede evaluar correctamente usando una entrada
pre-evento y una máscara histórica como etiqueta, y comparando A contra B.

## 2. Cómo se entrenó con antes y máscara

Cada ejemplo tiene:

```text
X = frame Sentinel-2 antes del evento
    + DEM + pendiente + NDVI + NDMI
    + clima antecedente opcional

Y = MASK binaria de la cicatriz/deslizamiento observado
```

La máscara no se calcula a partir de la imagen pre-evento. Es una anotación del patch
que indica dónde se observó el deslizamiento. En Sen12Landslides, `MASK` es estática y
se repite en los 15 tiempos; se toma la máscara del patch y se selecciona como entrada
un frame cuyo índice cumple:

```text
time[pre] < event_date <= time[post]
```

Por tanto, el modelo aprende una asociación difícil: reconocer señales de terreno,
superficie y contexto que preceden a una cicatriz que aún no es visible. La imagen
post-evento sólo se usa en un control diagnóstico o para justificar una etiqueta.

## 3. Qué datasets usamos realmente

### Sen12Landslides

Es el único dataset supervisado base. Aporta Sentinel-2, DEM, máscaras, fechas,
coordenadas e inventarios regionales.

Usamos:

- 10 bandas Sentinel-2;
- DEM y máscara;
- `pre_post_dates` para separar pasado y futuro;
- coordenadas WGS84 para consultar clima;
- inventario/región para construir splits.

No usamos Sentinel-1 en la U-Net actual.

### Open-Meteo / ERA5 / ERA5-Land

No es un segundo dataset de imágenes ni una etiqueta. Es una tabla climática construida
uniendo cada patch por coordenada y fecha de evento. Aporta:

```text
rain24, rain72, rain7d, rain_max_1h,
soil_moisture_0_7, soil_moisture_7_28
```

Las ventanas son anteriores al evento: `[event_date - Δ, event_date)`.

### Chosica

Chosica no se agregó al entrenamiento porque todavía no tiene máscaras locales
supervisadas. Sí se usaron sus datos para construir un input de inferencia:

- Sentinel-2 de Earth Search;
- Copernicus GLO-30;
- seis variables climáticas Open-Meteo;
- GEOCATMIN como contraste y candidatos de validación.

El MDT de dron y `La Ronda.ecw` no entraron a la red.

### Landslide4Sense

No hicimos un match ni fusionamos Landslide4Sense con Sen12Landslides. Se usó sólo
como contexto bibliográfico/benchmark para interpretar por qué el F1 publicado es más
alto. Sus modelos resuelven principalmente detección de cicatrices visibles
post-evento; nuestro experimento intenta usar la escena pre-evento.

## 4. U-Net 2D frente a U-Net 3D

### Nuestra U-Net 2D

Recibe una imagen multicanal:

```text
(canales, 128, 128)
```

Es adecuada para la pregunta que quisimos aislar: una escena pre-evento más el clima
antecedente.

### Qué hace una U-Net 3D

Una U-Net 3D/espacio-temporal recibe una secuencia:

```text
(tiempo, canales, alto, ancho)
```

Puede aprender cambios temporales y comparar varios frames. El paper de
Sen12Landslides usa modelos espacio-temporales como ConvGRU, U-TAE, U-Net 3D y
U-ConvLSTM, con la secuencia temporal del benchmark.

### ¿Pudimos usarla?

Sí, técnicamente. Pero habría que decidir una de dos tareas distintas:

1. usar todos los frames, incluidos post-evento: detectar cicatrices ya visibles;
2. usar sólo frames anteriores: hacer predicción preventiva real.

La primera reproduce mejor el benchmark, pero no responde la pregunta de anticipación.
La segunda exige más memoria, más datos temporales válidos y un protocolo diferente.
Elegimos U-Net 2D para evitar que el modelo mirara el futuro y para hacer una ablación
limpia A vs B. La U-Net 3D queda como extensión futura, no como una comparación que se
pueda insertar sin cambiar la tarea.

## 5. Los splits: no son dos datasets distintos

Todos salen del mismo conjunto Sen12Landslides; son diferentes formas de particionarlo.

### Split oficial

```text
train: 3192
val:    798
test:   998
```

Es comparable con el benchmark publicado, pero train y test comparten regiones. El
modelo puede beneficiarse de autocorrelación geográfica; por eso sirve como referencia,
no como prueba de transferencia a Chosica.

### `lio` — leave-inventory-out

Separamos inventarios completos. Algunas regiones entrenan, otras validan y otras se
reservan como test sin que el modelo las vea nunca. El test incluye, entre otras,
Thrissur, Hokkaido, Kyrgyzstan2 y China.

Este split responde la pregunta: “¿qué pasa cuando la geografía cambia?”. Es el proxy
experimental de Chosica, que tampoco pertenece al dataset.

### `lio_rain`

Es una variante que conserva sólo regiones/eventos asociados a lluvia. Es más cercana
al fenómeno de huaicos, pero deja pocos inventarios y es estadísticamente más inestable.

### `pn_lio`

Es `lio` con negativos emparejados: patches sin cicatriz, pero asociados a la misma
fecha/lluvia y región de un positivo cercano. No es otro dataset; es una ampliación de
la cohorte para que el clima pueda distinguir “llovió y falló” de “llovió y no falló”.

### Control post-evento

Usamos la misma cohorte y los mismos splits, pero cambiamos sólo el frame pre por post.
El modelo mejora de aproximadamente F1 0.19 a 0.56. Eso demuestra que la red está sana,
pero también que detectar una cicatriz visible es mucho más fácil que anticiparla.

## 6. Métricas

Definimos una matriz de confusión por píxel:

| | Real positivo | Real negativo |
|---|---:|---:|
| Predicho positivo | TP | FP |
| Predicho negativo | FN | TN |

### Accuracy

```text
(TP + TN) / (TP + TN + FP + FN)
```

No la usamos como métrica principal. Con pocos píxeles de cicatriz, predecir todo
negativo puede dar accuracy alta sin encontrar ningún deslizamiento.

### Precision

```text
TP / (TP + FP)
```

De los píxeles que el modelo marcó, cuántos eran realmente positivos. Mide falsas
alarmas espaciales.

### Recall / sensibilidad

```text
TP / (TP + FN)
```

De la cicatriz real, cuánto encontró. Un recall bajo significa que se escapan partes
del deslizamiento.

### F1

```text
2 * Precision * Recall / (Precision + Recall)
```

Promedio armónico de precision y recall. Es útil, pero depende del umbral de
probabilidad elegido. En una región nueva, un umbral calibrado en train puede hacer que
el F1 parezca peor aunque el ordenamiento de riesgos todavía sea útil.

### IoU / Jaccard

```text
TP / (TP + FP + FN)
```

Mide la intersección entre máscara predicha y máscara real respecto a su unión. Penaliza
fuertemente áreas sobrantes y faltantes; es una métrica natural para segmentación.

### AP / PR-AUC

Average Precision resume la curva precision-recall al variar el umbral. Es la métrica
principal para este proyecto porque no depende de elegir un solo umbral y resiste mejor
el desbalance que accuracy o ROC-AUC.

### Baseline trivial

Predecir todos los píxeles como positivos. No es un modelo útil, sino una vara:

```text
F1_baseline = 2p / (1+p)
AP_baseline = p
```

Si el modelo queda por debajo, no está aportando suficiente discriminación para ese
test, aunque su F1 absoluto parezca grande.

### Calibración

La calibración pregunta si una probabilidad 0.8 ocurre aproximadamente el 80 % de las
veces. Un cambio de F1 producido sólo por mover el umbral no prueba que la red aprendió
mejores representaciones; por eso comparamos siempre AP y F1 a umbral seleccionado en
validation, nunca en test.

## 7. Cómo leer nuestros resultados

- En el split oficial, el Modelo A pre-evento obtuvo F1≈0.184 y el B F1≈0.192: el clima
  aporta poco bajo esa partición.
- En `lio`, la caída muestra el costo de transferir a regiones no vistas. Ese resultado
  es más relevante para Chosica que el split oficial.
- En el control post-evento, F1≈0.56: el modelo sí puede segmentar cuando la cicatriz
  aparece en la imagen.
- En Chosica no existe todavía una métrica verdadera porque no hay máscara local
  independiente. Sólo tenemos diagnóstico de shift, mapa exploratorio y comparación
  cualitativa con GEOCATMIN.

## 8. Cómo explicar `La Ronda.ecw`

`La Ronda.ecw` es una ortofoto local de muy alta resolución, aproximadamente 3 cm, y
no es compatible directamente con una red entrenada a 10 m. Se puede usar en tres
formas correctas:

1. **Delineación de etiquetas:** ubicar con precisión el borde de una cicatriz o
   depósito y rasterizarlo después a 10 m.
2. **Control visual:** verificar caminos, viviendas, quebradas y cambios de cobertura
   que ayuden a interpretar el mapa, sin llamarlo ground truth automático.
3. **Futura red multirresolución:** usarla como entrada sólo si se diseña un nuevo
   modelo, se co-registra con Sentinel-2 y se reentrena con suficientes etiquetas.

No se debe redimensionar la ortofoto a 128×128 y entregarla como si fuera una banda
Sentinel-2: se perdería la semántica física y se introduciría un dominio nuevo sin
validación.

## 9. Frase recomendada para la exposición

> “Entrenamos una segmentación preventiva con imágenes anteriores al evento y máscaras
> históricas como supervisión. Usamos el split oficial para comparar con el benchmark y
> leave-region-out para saber si la señal sobrevive al cambio geográfico. No fabricamos
> un dataset local de Chosica a tiempo; por eso presentamos el input real de Chosica,
> el shift medido y un mapa exploratorio, dejando el etiquetado local y el fine-tuning
> como siguiente experimento falsable.”
