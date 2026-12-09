#!/bin/bash
# ab_remote.sh <N> <out> <dirA> <dirB> ...  : interleaved runs of fcd-prof
N=$1; OUT=$2; shift 2
: > $OUT
for i in $(seq 1 $N); do
  for d in "$@"; do
    ~/fcd_speed/$d/.build/release/fcd-prof 2>&1 | grep -v '^floor\|^#' | sed "s/^/$d|$i|/" >> $OUT
  done
done
echo done $OUT
