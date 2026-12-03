#!/bin/bash -e
# Copyright (c) Facebook, Inc. and its affiliates.

OUTPUT="inference_test_output"
NUM_GPUS=2
IMS_PER_GPU=2

CFG_LIST=( "$@" )
[ $# -gt 0 ] || CFG_LIST=( ./configs/quick_schedules/*inference_acc_test.yaml )

RULE="========================================================================"
printf '%s\n' "$RULE" "Configs to run:" "${CFG_LIST[*]}" "$RULE"

for cfg in "${CFG_LIST[@]}"; do
  printf '%s\n' "$RULE" "Running $cfg ..." "$RULE"
  python train_net.py --eval-only --num-gpus $NUM_GPUS --config-file "$cfg" \
    OUTPUT_DIR "$OUTPUT" SOLVER.IMS_PER_BATCH $((NUM_GPUS * IMS_PER_GPU))
  rm -rf $OUTPUT
done
