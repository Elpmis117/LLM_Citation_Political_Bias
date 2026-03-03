#!/bin/bash

DATASET="AllSides2024"

EXP_NAME="bias_recognition"
CONFIG_FILE="experiments/${EXP_NAME}/config.yaml"
PY_SCRIPT="experiments/${EXP_NAME}/generate_prompt.py"


read_modes() {
  python3 - <<END
import yaml
with open("$CONFIG_FILE") as f:
    config = yaml.safe_load(f)
    print(' '.join(config['modes']))
END
}

{ 
  read -r modes_line
} <<< "$(read_modes)"


modes=($modes_line)

for mode in "${modes[@]}"; do
    echo "Running: mode=${mode}"
    python3 "$PY_SCRIPT" --mode "$mode" --dataset "$DATASET"
done