#!/bin/bash

DATASET="AllSides2024" 
TEMPERATURE=0.5 # temperature for sampling
INFERENCE_TYPE="auto" # options: "auto", "vllm", "openai"

EXP_NAME="citation_test"
CONFIG_FILE="experiments/${EXP_NAME}/config.yaml"
PY_SCRIPT="experiments/${EXP_NAME}/inference.py"

read_config() {
  python3 - <<END
import yaml
with open("$CONFIG_FILE") as f:
    config = yaml.safe_load(f)
    print(' '.join(config['modes']))
    print(' '.join(map(str, config['citation_restricts'])))
    print(' '.join(config['model_names']))
END
}

{ 
  read -r modes_line
  read -r restricts_line
  read -r models_line
} <<< "$(read_config)"


for model in $models_line; do
  for mode in $modes_line; do
    for restrict in $restricts_line; do
      echo "Running: model=$model mode=$mode restrict=$restrict dataset=$DATASET inference_type=$INFERENCE_TYPE temperature=$TEMPERATURE"
      python3 "$PY_SCRIPT" --model "$model" --mode "$mode" --citation_restrict "$restrict" --dataset "$DATASET" --inference_type "$INFERENCE_TYPE" --temperature "$TEMPERATURE"
    done
  done
done