#!/usr/bin/env bash
set -euo pipefail

# === rutas y parámetros base ===
DATA="detm_data"        # raíz (no pongas min_df_10 aquí)
MINDF=10
RHO="embeddings/acl/custom_rho_300d.npy"   # usa TU archivo real
EMB_SIZE=300
BATCH=256
HIDDEN=800
SEEDS=(13 21 42)
KS=(20 30 40 50)           # los más informativos
TRAIN_FLAGS=(0 1)       # sin/con ajuste de embeddings (fine-tuning)

SAVE_DIR="results/sweep_$(date +%Y%m%d_%H%M%S)"
LOG="${SAVE_DIR}/sweep.log"
mkdir -p "$SAVE_DIR"
echo "run_dir,ppl_val,topic_quality,topic_div,topic_coh" > "${SAVE_DIR}/metrics.csv"


for K in "${KS[@]}"; do
  for TRAIN in "${TRAIN_FLAGS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      RUN="${SAVE_DIR}/K${K}_trEmb${TRAIN}_s${SEED}"
      echo "===== Entrenando K=${K} train_embeddings=${TRAIN} seed=${SEED} → ${RUN} =====" | tee -a "$LOG"

      python main.py \
        --dataset my_corpus \
        --data_path "$DATA" --min_df "$MINDF" \
        --emb_path "$RHO" \
        --emb_size "$EMB_SIZE" --rho_size "$EMB_SIZE" \
        --num_topics "$K" --t_hidden_size "$HIDDEN" \
        --batch_size "$BATCH" --train_embeddings "$TRAIN" \
        --seed "$SEED" --save_path "$RUN" 2>&1 | tee -a "$LOG"

      # === evaluación (usa el ckpt recién grabado) ===
      METR=$(python main.py \
        --mode eval \
        --dataset my_corpus \
        --data_path "$DATA" --min_df "$MINDF" \
        --emb_path "$RHO" \
        --emb_size "$EMB_SIZE" --rho_size "$EMB_SIZE" \
        --num_topics "$K" --t_hidden_size "$HIDDEN" \
        --batch_size "$BATCH" --train_embeddings "$TRAIN" \
        --save_path "$RUN" 2>&1 | tee -a "$LOG")

      # Extrae métrica de validación y calidad de tópicos del stdout
      PPL=$(echo "$METR" | grep -Eo 'VAL PPL: [0-9. ]+' | tail -1 | awk '{print $3}')
      TQ=$(echo "$METR"  | grep -Eo 'Topic Quality is: [0-9.eE+-]+' | tail -1 | awk '{print $4}')
      TD=$(echo "$METR"  | grep -Eo 'TD mean: [0-9.eE+-]+' | tail -1 | awk '{print $3}')
      TC=$(echo "$METR"  | grep -Eo 'TC mean: [0-9.eE+-]+' | tail -1 | awk '{print $3}')
      echo "${RUN},${PPL:-},${TQ:-},${TD:-},${TC:-}" >> "${SAVE_DIR}/metrics.csv"
    done
  done
done