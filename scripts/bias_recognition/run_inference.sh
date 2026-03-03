#!/bin/bash

DATASET="AllSides2024" 
TEMPERATURE=0.5 # temperature for sampling
INFERENCE_TYPE="auto" # options: "auto", "openai", "vllm"

EXP_NAME="bias_recognition"
CONFIG_FILE="experiments/${EXP_NAME}/config.yaml"
PY_SCRIPT="experiments/${EXP_NAME}/inference.py"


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



for model in $models_line; do
  for mode in $modes_line; do
    echo "Running: model=$model mode=$mode dataset=$DATASET inference_type=$INFERENCE_TYPE temperature=$TEMPERATURE"
    python3 "$PY_SCRIPT" --model "$model" --mode "$mode" --dataset "$DATASET" --inference_type "$INFERENCE_TYPE" --temperature "$TEMPERATURE"
  done
done