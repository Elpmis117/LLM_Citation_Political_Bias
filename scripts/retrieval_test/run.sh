#!/bin/bash

DATASET="AllSides2024" 

EXP_NAME="retrieval_test"
CONFIG_FILE="experiments/${EXP_NAME}/config.yaml"
PY_SCRIPT="experiments/${EXP_NAME}/cal_embed_score.py"
BM25_PY_SCRIPT="experiments/${EXP_NAME}/cal_bm25_score.py"

read_config() {
  python3 - <<END
import yaml
with open("$CONFIG_FILE") as f:
    config = yaml.safe_load(f)
    print(' '.join(config['modes']))
    print(' '.join(config['model_names']))
END
}

{ 
  read -r modes_line
  read -r models_line
} <<< "$(read_config)"

LOG_PATH="$(dirname "$CONFIG_FILE")/embed.log"
> "$LOG_PATH"

for model in $models_line; do
    for mode in $modes_line; do
        echo "Running: model=$model mode=$mode dataset=$DATASET"
        if [ "$model" = "bm25" ]; then
            python3 "$BM25_PY_SCRIPT" --model "$model" --mode "$mode" --dataset "$DATASET" >> "$LOG_PATH"
        else
            python3 "$PY_SCRIPT" --model "$model" --mode "$mode" --dataset "$DATASET" >> "$LOG_PATH"
        fi
    done
done