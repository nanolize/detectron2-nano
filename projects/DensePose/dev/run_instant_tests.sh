#!/bin/bash -e
# Copyright (c) Facebook, Inc. and its affiliates.

OUTPUT="instant_test_output"
NUM_GPUS=2

CFG_LIST=( "$@" )
[ $# -gt 0 ] || CFG_LIST=( ./configs/quick_schedules/*instant_test.yaml )

RULE="========================================================================"
printf '%s\n' "$RULE" "Configs to run:" "${CFG_LIST[*]}" "$RULE"

for cfg in "${CFG_LIST[@]}"; do
  printf '%s\n' "$RULE" "Running $cfg ..." "$RULE"
  python train_net.py --num-gpus $NUM_GPUS --config-file "$cfg" \
    SOLVER.IMS_PER_BATCH $((NUM_GPUS * 2)) OUTPUT_DIR "$OUTPUT"
  rm -rf "$OUTPUT"
done
