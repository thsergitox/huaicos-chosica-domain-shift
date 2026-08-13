# ⚠️ Este beamer es del proyecto ANTERIOR al pivote — NO presentarlo

`huaicos.tex` y `huaicos.pdf` (compilados el 12-ago-2026) corresponden al planteo
**descartado**: predicción tabular de ocurrencia de huaicos en Chosica con 17 eventos
reportados, la objeción del umbral intensidad-duración y XGBoost.

Verificado por conteo sobre `huaicos.tex`:

```
"umbral"        25 menciones
"quebrada"      25
"IMERG"          8
"17 eventos"     8
"tabular"        6
"XGBoost"        3
"Sen12"          0   <-- el dataset actual no aparece
"U-Net"          0   <-- el modelo actual no aparece
```

## Qué cambió

Desde el 13-ago-2026 el proyecto es **segmentación píxel a píxel de susceptibilidad**
sobre Sen12Landslides (13,628 patches Sentinel-2 globales), con una ablación controlada
U-Net 14 canales vs. 20 canales, y transferencia a Chosica como aplicación. Nada de eso
está en este deck.

## De dónde sacar el contenido correcto

1. [`../guion_ppt_huaicos_15min_con_fuentes.md`](../guion_ppt_huaicos_15min_con_fuentes.md)
   — guion actualizado, con la nueva **Diapositiva 8b** (los dos protocolos de evaluación,
   que es el argumento científico central) y un **banco de preguntas del jurado** con
   números medidos.
2. [`../decisiones_verificadas_2026-08-13.md`](../decisiones_verificadas_2026-08-13.md)
   — fuente de verdad: qué se verificó, con qué método y qué número.
3. [`../figuras/`](../figuras/) — figuras generadas de datos reales.
4. `../../data/results/ablation_summary.csv` — métricas finales.

Se conserva el archivo por historia, no por utilidad.
