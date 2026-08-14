# Huaicos: segmentación multimodal y transferencia a Chosica

Proyecto reproducible para estudiar la susceptibilidad espacial a deslizamientos
inducidos por lluvia con una U-Net 2D. El modelo se entrena sobre
[Sen12Landslides](https://huggingface.co/datasets/paulhoehn/Sen12Landslides) y se
evalúa bajo un protocolo de regiones completas fuera del entrenamiento (`lio`),
usando Lurigancho-Chosica (Lima, Perú) como dominio objetivo.

> **Conclusión principal:** Chosica está fuera del dominio de entrenamiento. El
> corrimiento mediano es **1.07 σ**, el doble que la peor región no vista evaluada,
> y 8 de 14 canales se desplazan más de 1 σ. Por eso el mapa de Chosica no se
> presenta como un producto de susceptibilidad validado.

## Qué pregunta responde

Se comparan dos redes idénticas, con una sola diferencia controlada:

| Modelo | Canales | Entrada |
|---|---:|---|
| **A / sin clima** | 14 | 10 bandas Sentinel-2 + DEM + pendiente + NDVI + NDMI |
| **B / con clima** | 20 | los 14 anteriores + 6 variables climáticas antecedentes |

El split oficial comparte regiones entre train y test, así que no basta para medir
transferencia. El protocolo `lio` deja regiones enteras fuera del entrenamiento y
es la referencia usada para razonar sobre Chosica.

## Resultado para Chosica

El diagnóstico se hizo **antes de inferir**, comparando 100 patches de 128×128 a 10 m
contra las estadísticas empíricas del train `lio`:

| Indicador | Resultado |
|---|---:|
| AOI | 12.8 × 12.8 km, Lurigancho-Chosica |
| Imagen | Sentinel-2 `S2B_18LUM_20221206_0_L2A`, 0 % inservible |
| Corrimiento mediano | **1.07 σ** |
| Canales con `|shift| > 1 σ` | **8 de 14** |
| Mayor corrimiento | B12: **+3.47 σ** |
| B12 fuera de ±3σ | **74.3 %** de píxeles |
| Mejor análogo disponible | Kyrgyzstan1: 0.75 σ |

La firma B12/B11 altos y NDVI/NDMI bajos es consistente con el ambiente árido de
Chosica. Además, el clima de los 100 patches cae en una sola celda ERA5: el
`rain7d` obtenido es 14.5 mm, pero esa celda promedia desierto costero en lugar de
la lluvia de la cuenca alta donde se activan los huaicos.

## Estrategia de adaptación medida

Las alternativas se probaron en las cuatro regiones no vistas de `lio`, que funcionan
como laboratorio etiquetado para el dominio objetivo:

1. **Normalización por región, sin etiquetas:** F1 +88 % y AP +19 %; es una mejora
   gratuita, pero queda en 0.89× el baseline trivial.
2. **Fine-tuning local:** las primeras 5 etiquetas principalmente recalibran el
   umbral; el aprendizaje del modelo aparece desde 25. Con 50 patches se obtuvo
   AP 2.25× y F1 2.46× el baseline trivial, sin observar plateau.
3. **Reentrenamiento con cordillera:** debe planificarse porque ningún inventario de
   Sen12Landslides está en Sudamérica.

**Recomendación:** normalizar por región y luego fine-tunear con un inventario local
de al menos 25–50 patches delineados. Sin etiquetas locales no existe una métrica de
desempeño honesta en Chosica.

## Datos, canales y ampliación local

La fuente es **Sen12Landslides**: 13,628 patches de 128×128 a 10 m, 15 tiempos por
patch y 16 inventarios; el benchmark anotado `S12LS-LD` contiene 4,988 patches. La
etiqueta es una máscara binaria estática de cicatriz. El proyecto usa un frame
Sentinel-2 **pre-evento**, no la imagen posterior.

- **Modelo A:** B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12, DEM, pendiente,
  NDVI y NDMI.
- **Modelo B:** esos 14 más `rain24`, `rain72`, `rain7d`, `rain_max_1h`,
  `soil_moisture_0_7` y `soil_moisture_7_28` de Open-Meteo/ERA5/ERA5-Land.
- **Datos extra para Chosica:** Sentinel-2 de Earth Search, Copernicus GLO-30,
  GEOCATMIN/INGEMMET y un MDT/ortofoto local para validación o delineación; el MDT
  de dron, la ortofoto y PeruSAT no son canales actuales de la red.

La guía [`docs/guia_datos_y_validacion_chosica.md`](docs/guia_datos_y_validacion_chosica.md)
especifica cómo crear las máscaras con evidencia post-evento, qué bandas conservar,
cómo incorporar lluvia local, cómo aumentar el dataset sin fuga y cómo decidir entre
modelo congelado, fine-tuning o reentrenamiento mixto. El manifest de ejemplo y el
validador rechazan fechas imposibles, máscaras inválidas y eventos repartidos entre
train/val/test.

## Documentos importantes

- [`docs/guia_datos_y_validacion_chosica.md`](docs/guia_datos_y_validacion_chosica.md):
  inventario completo de datos, canales, fuentes climáticas, protocolo para crear
  etiquetas locales, reentrenamiento y validación sin fuga.
- [`docs/metricas_splits_y_modelos.md`](docs/metricas_splits_y_modelos.md):
  explicación de la ablación, el antes→máscara, splits, U-Net 2D/3D, métricas,
  Landslide4Sense y el uso correcto de `La Ronda.ecw`.
- [`docs/plan_exposicion_y_entregables.md`](docs/plan_exposicion_y_entregables.md):
  mapa de tareas y archivos de la exposición.
- [`docs/chosica_eventos_y_disponibilidad.md`](docs/chosica_eventos_y_disponibilidad.md):
  plots antes/después del dataset y auditoría de las fechas históricas de Chosica.
- [`docs/chosica_shift_dominio_2026-08-13.md`](docs/chosica_shift_dominio_2026-08-13.md):
  diagnóstico de shift, selección de imagen, DEM, inferencia y adaptación.
- [`docs/decisiones_verificadas_2026-08-13.md`](docs/decisiones_verificadas_2026-08-13.md):
  fuente de verdad sobre la semántica real de Sen12Landslides y el rediseño experimental.
- [`docs/resumen_final.md`](docs/resumen_final.md): síntesis de resultados.
- [`docs/beamer/huaicos.tex`](docs/beamer/huaicos.tex): presentación LaTeX.
- [`docs/beamer/huaicos_exposicion_tikz.tex`](docs/beamer/huaicos_exposicion_tikz.tex):
  presentación editable de 16 diapositivas con diagramas TikZ, inputs y salida de Chosica.
- [`docs/beamer/huaicos_exposicion_tikz.pptx`](docs/beamer/huaicos_exposicion_tikz.pptx):
  exportación PowerPoint lista para exponer; el `.tex` es la fuente editable.
- [`docs/figuras/`](docs/figuras/): figuras generadas para el análisis y la presentación.

## Estructura

```text
src/huaicos/
  chosica/     grilla, armonización Sentinel-2, DEM y domain shift
  climate/     ventanas temporales y cliente Open-Meteo/ERA5
  dataset/     inventario, splits, negativos y caché
  features/    frames, índices, terreno y tensores
  models/      U-Net
  training/    loop, pérdidas y métricas
scripts/
  01..08       inventario, clima, caché, entrenamiento y reportes
  09           diagnóstico de calibración
  09..13       patches, shift, DEM, inferencia y adaptación en Chosica
  14..15       control post-evento y consolidación de resultados
tests/         273 pruebas unitarias, incluyendo validación de etiquetas locales
docs/          decisiones, resultados, análisis y presentación
data/reference/ splits, normalización y ubicaciones de referencia
```

Los datos crudos, cachés, checkpoints y entornos locales están excluidos mediante
`.gitignore`: el repositorio contiene código, documentación, figuras y metadatos
pequeños, no los 38+ GB del dataset ni pesos binarios.

El repositorio también incluye [`data/reference/chosica_manifest.example.csv`](data/reference/chosica_manifest.example.csv),
[`data/reference/chosica_splits.example.json`](data/reference/chosica_splits.example.json)
y `scripts/16_validate_chosica_labels.py`. Estos archivos documentan y validan el
formato necesario para incorporar cicatrices etiquetadas de Chosica sin mezclar un
mismo evento entre train, validation y test.

## Reproducir

Requiere Python 3.12+ y [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
pytest
```

Para reconstruir el pipeline completo, descargar primero Sen12Landslides en
`data/sen12ls/` y generar los artefactos en orden:

```bash
python scripts/01_build_inventory.py
python scripts/02_fetch_climate.py
python scripts/03_build_cache.py
python scripts/04_train_ablation.py
python scripts/06_build_negatives.py
python scripts/07_train_with_negatives.py
python scripts/08_report.py
```

El análisis de Chosica usa la secuencia:

```bash
python scripts/09_chosica_patches.py
python scripts/10_chosica_domain_shift.py
python scripts/11_chosica_dem_check.py
python scripts/12_chosica_inference.py
python scripts/13_adaptacion_dominio.py
```

Las consultas climáticas usan el histórico de
[Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api), sin credenciales.
La ventana temporal es semiabierta `[cutoff - Δ, cutoff)`, por lo que no incorpora
información del día del evento.

## Limitaciones y uso responsable

- La salida es **susceptibilidad espacial**, no intensidad ni alerta operativa.
- Chosica no tiene etiquetas locales suficientes para validar el mapa; las métricas
  de las regiones `lio` son un laboratorio de adaptación, no una validación local.
- ERA5 aporta contexto escalar por patch y no resuelve la lluvia orográfica de la
  cuenca alta.
- El dataset tiene autocorrelación espacial y patches con máscaras que agrupan más de
  un evento; ambas restricciones están documentadas y controladas en los documentos
  de decisiones.

## Licencia y atribución

El código de este repositorio se publica para investigación y reproducibilidad. Los
datos Sentinel-2, Sen12Landslides, Copernicus DEM, Open-Meteo y GEOCATMIN mantienen
sus propias licencias y condiciones de atribución; consulte sus fuentes antes de
redistribuirlos.
