#!/bin/bash

DATASET="AllSides2024" 

EXP_NAME="citation_test"
CONFIG_FILE="experiments/${EXP_NAME}/config.yaml"
PY_SCRIPT="experiments/${EXP_NAME}/generate_prompt.py"


read_modes_and_restricts() {
  python3 - <<END
import yaml
with open("$CONFIG_FILE") as f:
    config = yaml.safe_load(f)
    print(' '.join(config['modes']))
    print(' '.join(map(str, config['citation_restricts'])))
END
}

{ 
  read -r modes_line
  read -r restricts_line
} <<< "$(read_modes_and_restricts)"


modes=($modes_line)
restricts=($restricts_line)

for mode in "${modes[@]}"; do
  for restrict in "${restricts[@]}"; do
    echo "Running: mode=${mode} citation_restrict=${restrict} dataset=${DATASET}"
    python3 "$PY_SCRIPT" --mode "$mode" --citation_restrict "$restrict" --dataset "$DATASET"
  done
done