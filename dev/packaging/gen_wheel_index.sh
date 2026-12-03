#!/bin/bash -e
# Writes the index.html pages of a directory of wheels laid out as <cuda>/<torch>/*.whl.

root=$(readlink -f $1)
if [[ -z "$root" ]]; then
  echo "Usage: ./gen_wheel_index.sh /absolute/path/to/wheels"
  exit
fi

export LC_ALL=C  # reproducible sort; breaks when a version xx.10 is released

# links to the wheel paths on stdin, as index.html of the current directory
write_index() {
  echo "Creating $PWD/index.html ..."
  while read -r whl; do
    echo "<a href=\"${whl/+/%2B}\">$whl</a><br>"
  done > index.html
}

list_wheels() {
  find . -type f -name '*.whl' -printf '%P\n' | sort -r
}

for cu in cpu cu92 cu100 cu101 cu102 cu110 cu111 cu113; do
  mkdir -p "$root/$cu"
  cd "$root/$cu"
  # per detectron2 version, only the wheel of the latest torch version: sort by torch
  # version, then stable and unique by the file name
  find -type f -name '*.whl' -printf '%P\n' \
    | sort -k 1 -r | sort -t '/' -k 2 --stable -r --unique | write_index

  for torch in torch*; do
    cd "$root/$cu/$torch"
    list_wheels | write_index
  done
done

cd "$root"
list_wheels | write_index
