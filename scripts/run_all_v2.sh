#!/usr/bin/env bash
# Reconstruye las cachés con la pendiente corregida y repite todos los experimentos.
#
# Espera a que termine la ablación en curso: las cachés se leen por memmap y
# sobrescribirlas mientras el entrenamiento las lee corrompe el tensor.
set -u
cd /home/sergi/Documents/projects/wintercamp
PY=.venv/bin/python
LOG=/tmp/v2

mkdir -p "$LOG"

echo "[$(date +%H:%M:%S)] esperando a que termine la ablación v1..."
while pgrep -f "04_train_ablation" > /dev/null; do sleep 20; done

echo "[$(date +%H:%M:%S)] archivando resultados v1 (pendiente con bandeado)"
mkdir -p data/results_v1_slope_bug
cp data/results/*.csv data/results/*.json data/results_v1_slope_bug/ 2>/dev/null

echo "[$(date +%H:%M:%S)] 1/5 caché de positivos con pendiente corregida"
$PY -u scripts/03_build_cache.py > "$LOG/cache.log" 2>&1 || { echo "FALLÓ cache"; exit 1; }

echo "[$(date +%H:%M:%S)] 2/5 caché con negativos"
$PY -u scripts/06_build_negatives.py > "$LOG/negativos.log" 2>&1 || { echo "FALLÓ negativos"; exit 1; }

echo "[$(date +%H:%M:%S)] 3/5 ablación A vs B, ambos protocolos, 60 épocas"
$PY -u scripts/04_train_ablation.py --epochs 60 --base 32 --protocols official,lio \
    > "$LOG/ablacion.log" 2>&1 || { echo "FALLÓ ablación"; exit 1; }

echo "[$(date +%H:%M:%S)] 4/5 ablación con negativos, leave-region-out, 60 épocas"
$PY -u scripts/07_train_with_negatives.py --epochs 60 --base 32 --protocols lio \
    > "$LOG/negativos_train.log" 2>&1 || { echo "FALLÓ entrenamiento con negativos"; exit 1; }

echo "[$(date +%H:%M:%S)] 5/5 figuras"
$PY -u scripts/05_figures.py > "$LOG/figuras.log" 2>&1 || echo "AVISO: figuras con errores"

echo "[$(date +%H:%M:%S)] LISTO"
echo "--- ablación ---"
cat data/results/ablation_summary.csv
echo "--- con negativos ---"
cat data/results/ablation_summary_negatives.csv 2>/dev/null
