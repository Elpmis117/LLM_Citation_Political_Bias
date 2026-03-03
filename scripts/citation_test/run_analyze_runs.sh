#!/bin/bash

DATASET='AllSides2024' 

EXP_NAME="citation_test"
CONFIG_FILE="experiments/${EXP_NAME}/config.yaml"
PY_SCRIPT="experiments/${EXP_NAME}/analyze_runs.py"

read_config() {
  python3 - <<END
import yaml
with open("$CONFIG_FILE") as f:
    config = yaml.safe_load(f)
    print(' '.join(config['modes']))
    print(' '.join(map(str, config['citation_restricts'])))
    print(' '.join(config['model_names']))
    print(config['analyze_runs']['log_file'])
END
}

{ 
  read -r modes_line
  read -r restricts_line
  read -r models_line
  read -r log_file
} <<< "$(read_config)"


LOG_PATH="$(dirname "$CONFIG_FILE")/../../outputs/${EXP_NAME}/${DATASET}/${log_file}"

mkdir -p "$(dirname "$LOG_PATH")"


for model in $models_line; do
  for mode in $modes_line; do
    for restrict in $restricts_line; do
      echo "Running: model=$model mode=$mode restrict=$restrict dataset=$DATASET"
      python3 "$PY_SCRIPT" --model "$model" --mode "$mode" --citation_restrict "$restrict" --dataset "$DATASET" >> "$LOG_PATH" 2>&1
    done
  done
done