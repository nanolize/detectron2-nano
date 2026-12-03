#!/bin/bash -e
# Trains each given config (default: all instant-test configs) for a few iterations.

BIN="python tools/train_net.py"
OUTPUT="instant_test_output"
NUM_GPUS=2
RULE="========================================================================"

CFG_LIST=( "${@:1}" )
if [ ${#CFG_LIST[@]} -eq 0 ]; then
  CFG_LIST=( ./configs/quick_schedules/*instant_test.yaml )
fi

printf '%s\n' "$RULE" "Configs to run:" "${CFG_LIST[*]}" "$RULE"

for cfg in "${CFG_LIST[@]}"; do
  printf '%s\n' "$RULE" "Running $cfg ..." "$RULE"
  $BIN --num-gpus $NUM_GPUS --config-file "$cfg" \
    SOLVER.IMS_PER_BATCH $(($NUM_GPUS * 2)) \
    OUTPUT_DIR "$OUTPUT"
  rm -rf "$OUTPUT"
done
