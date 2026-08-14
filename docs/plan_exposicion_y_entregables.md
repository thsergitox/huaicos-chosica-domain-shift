# Plan de exposición y entregables

## Tarea 1 — Mostrar todos los inputs

**Archivo/script:** `scripts/17_make_exposure_figures.py`

**Salidas:**

- `docs/figuras/input_entrenamiento_14canales.png`
- `docs/figuras/input_chosica_14canales.png`
- `docs/figuras/clima_entrenamiento_vs_chosica.png`

Incluyen los 14 canales espaciales, la máscara de entrenamiento y la comparación
climática train–Chosica.

Para el nuevo contraste temporal también se generaron:

- `docs/figuras/dataset_patch_pre_vs_post.png`: patch real antes/después y máscara.
- `docs/figuras/chosica_mapa_2017-01-15.png`
- `docs/figuras/chosica_mapa_2023-03-14.png`
- `docs/figuras/chosica_mapa_2023-03-15.png`
- `docs/figuras/chosica_eventos_probabilidades.png`
- `docs/figuras/chosica_eventos_disponibilidad.png`

La auditoría de fechas y la explicación de por qué 1987, 2012 y 2015-03 no pueden
tener una inferencia Sentinel-2 están en `docs/chosica_eventos_y_disponibilidad.md`.

## Tarea 2 — Mostrar la inferencia de Chosica

**Archivos existentes:**

- `docs/figuras/chosica_mapa.png`: salida probabilística exploratoria.
- `docs/figuras/chosica_shift_dominio.png`: shift por canal y comparación regional.
- `data/results/chosica_inferencia.csv`: resumen numérico.
- `data/derived/chosica/mapas_probabilidad.npz`: mapas rasterizados de probabilidad.

Debe mostrarse con el caveat: no existe todavía una máscara local independiente.

## Tarea 3 — Explicar datasets, splits, U-Net y métricas

**Documento:** `docs/metricas_splits_y_modelos.md`

Aclara que no se fusionó Landslide4Sense, que `lio` no es otro dataset y que la
ablación A/B cambia sólo el bloque climático.

## Tarea 4 — Explicar cómo usar `La Ronda.ecw`

Incluido en `docs/metricas_splits_y_modelos.md`: sirve para delinear etiquetas y
contraste visual; no es una banda actual de la U-Net.

## Tarea 5 — Diagramas TikZ y pipeline completo

**Archivos:** `docs/beamer/huaicos_exposicion_tikz.tex` (fuente editable), `docs/beamer/huaicos_exposicion_tikz.pdf` y `docs/beamer/huaicos_exposicion_tikz.pptx` (presentación).

Contiene diagramas para:

1. datos de entrenamiento y canales;
2. construcción de `X` pre-evento y `Y` máscara;
3. Modelo A vs Modelo B;
4. splits oficial, `lio`, `lio_rain`, `pn_lio`;
5. transferencia a Chosica e inferencia;
6. flujo futuro de etiquetado local y fine-tuning.

Compilación:

```bash
cd docs/beamer
latexmk -pdf -interaction=nonstopmode huaicos_exposicion_tikz.tex
```

## Tarea 6 — Actualizar resultados

**Archivo modificado:** `docs/resultados.md`

Se añadió una aclaración del objetivo de ablación, el antes→máscara, los splits, la
comparación con Landslide4Sense y la diferencia U-Net 2D/3D.
