#!/bin/bash -e
# Downloads the 100 image subset of COCO val2017 that the tests use,
# into $DETECTRON2_DATASETS or else beside this script.

cd "${0%/*}"

BASE=https://dl.fbaipublicfiles.com/detectron2/annotations/coco
ROOT=${DETECTRON2_DATASETS:-./}
ROOT=${ROOT/#\~/$HOME}
mkdir -p $ROOT/coco/annotations

for anno in instances_val2017_100 person_keypoints_val2017_100; do
  dest=$ROOT/coco/annotations/$anno.json
  if [[ -s $dest ]]; then
    echo "$dest exists. Skipping ..."
  else
    wget $BASE/$anno.json -O $dest
  fi
done

if [[ -d $ROOT/coco/val2017 ]]; then
  echo "$ROOT/coco/val2017 exists. Skipping ..."
else
  dest=$ROOT/coco/val2017_100.tgz
  wget $BASE/val2017_100.tgz -O $dest
  tar xzf $dest -C $ROOT/coco/ && rm -f $dest
fi
