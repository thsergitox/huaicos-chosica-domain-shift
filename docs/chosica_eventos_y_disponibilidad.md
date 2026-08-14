# Eventos de huaicos de Chosica y disponibilidad de imágenes

## Qué se procesó

El script `scripts/19_chosica_event_maps.py` reconstruye el input de Chosica con
el mismo preprocesamiento del entrenamiento y ejecuta el modelo `lio/B_con_clima`.
Para cada fecha usa:

```text
Sentinel-2 pre-evento + DEM Copernicus GLO-30 + pendiente + NDVI + NDMI
+ seis variables climáticas Open-Meteo/ERA5
```

La fuente `notebooks/Chosica/lurigancho_chosica.shp` contiene **un polígono** del
distrito de Lurigancho-Chosica, no una tabla de puntos fechados. Se reproyecta a
EPSG:32718 y se recorta al AOI de 12.8 × 12.8 km antes de dibujarlo. Los puntos
cian son los peligros reportados que ya estaban disponibles en
`notebooks/zipfolder/Peligros_Geologicos.shp` y `Zonas_Criticas.shp`; son referencias
geográficas, no máscaras locales ni ground truth.

## Fechas solicitadas

| Fecha del evento | Input Sentinel-2 pre-evento | Resultado |
|---|---|---|
| 1987-03-09 | No existe Sentinel-2 | No se fabrica mapa retrospectivo |
| 2012-04-05 | No existe Sentinel-2 | No se fabrica mapa retrospectivo |
| 2015-03-23 | Es anterior a la disponibilidad operativa de Sentinel-2 | No se fabrica mapa retrospectivo |
| 2017-01-15 | Sentinel-2 `2017-01-11`, pero AOI con 72.8% inservible según SCL | Mapa exploratorio con advertencia de nubosidad |
| 2023-03-14 | Sentinel-2 `2022-12-06`, AOI 0% inservible | Mapa exploratorio |
| 2023-03-15 | Sentinel-2 `2022-12-06`, AOI 0% inservible | Mapa exploratorio |

El producto no puede inventar un frame pre-evento de 1987, 2012 o marzo de 2015.
Para esos eventos se necesitaría otra fuente histórica —por ejemplo Landsat si la
resolución fuera aceptable, fotografías aéreas, ortofotos o `La Ronda.ecw`— y un
nuevo pipeline de armonización. Tampoco se debe llamar “mapa de 2017 validado” al
resultado actual: el frame disponible tiene 72.8% de píxeles inservibles en el AOI.

La fecha del evento sólo determina el corte temporal de la consulta y el clima.
Por eso las dos fechas de 2023 usan el mismo frame Sentinel-2 despejado, pero sus
features climáticas y sus salidas pueden cambiar.

## Archivos generados

### Plot de entrenamiento: antes, después y etiqueta

```text
docs/figuras/dataset_patch_pre_vs_post.png
```

Es un patch real de Sen12Landslides. La primera imagen es el frame pre-evento que
entra a la red; la segunda es el frame post-evento que se excluye de la entrada
preventiva; la tercera es la `MASK` usada como etiqueta `Y`.

### Mapas por fecha disponible

```text
docs/figuras/chosica_mapa_2017-01-15.png
docs/figuras/chosica_mapa_2023-03-14.png
docs/figuras/chosica_mapa_2023-03-15.png
docs/figuras/chosica_eventos_probabilidades.png
docs/figuras/chosica_eventos_disponibilidad.png
```

### Tablas y cachés

```text
data/results/chosica_eventos_solicitados.csv
data/results/chosica_inferencia_2017-01-15.csv
data/results/chosica_inferencia_2023-03-14.csv
data/results/chosica_inferencia_2023-03-15.csv
data/derived/chosica_events/<fecha>/
```

## Interpretación correcta

Estas figuras muestran transferencia exploratoria del modelo y permiten comparar
la escena antes del evento con su salida. No son una evaluación cuantitativa local:
todavía no existe una máscara independiente de Chosica para calcular F1, IoU,
precision o recall. Para convertir una fecha en un ejemplo supervisado hay que
delinear primero la cicatriz con una fuente histórica y separar eventos usados para
crear etiquetas de los eventos reservados para validación.

## Reproducibilidad

```bash
./.venv/bin/python scripts/19_chosica_event_maps.py
```

La primera ejecución descarga los inputs Sentinel-2, DEM y clima de las fechas que
sí tienen cobertura. Las fechas históricas sin Sentinel-2 se registran en
`data/results/chosica_eventos_solicitados.csv` y se dejan explícitamente sin mapa.
