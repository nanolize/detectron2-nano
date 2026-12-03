#!/bin/bash -e
# Evaluates each given config (default: all inference accuracy tests), then runs the demo.

BIN="python tools/train_net.py"
OUTPUT="inference_test_output"
NUM_GPUS=2
RULE="========================================================================"

CFG_LIST=( "${@:1}" )
if [ ${#CFG_LIST[@]} -eq 0 ]; then
  CFG_LIST=( ./configs/quick_schedules/*inference_acc_test.yaml )
fi

printf '%s\n' "$RULE" "Configs to run:" "${CFG_LIST[*]}" "$RULE"

for cfg in "${CFG_LIST[@]}"; do
  printf '%s\n' "$RULE" "Running $cfg ..." "$RULE"
  $BIN --eval-only --num-gpus $NUM_GPUS --config-file "$cfg" OUTPUT_DIR $OUTPUT
  rm -rf $OUTPUT
done

printf '%s\n' "$RULE" "Running demo.py ..." "$RULE"
DEMO_BIN="python demo/demo.py"
COCO_DIR=datasets/coco/val2014
mkdir -pv $OUTPUT

set -v

$DEMO_BIN --config-file ./configs/quick_schedules/panoptic_fpn_R_50_inference_acc_test.yaml \
  --input $COCO_DIR/COCO_val2014_0000001933* --output $OUTPUT
rm -rf $OUTPUT
