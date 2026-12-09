#!/bin/bash
awk -F'|' '
BEGIN{ split("8K-Shear,8K-Fold-Impact,8K-SingleFold,8K-Rotated,32K-Shear",names,",") }
$3=="" { si[$1"|"$2]++; next }
{
  v=$1; line=$0; sc=names[si[$1"|"$2]]; be=substr($3,1,11); gsub(/ +$/,"",be);
  match(line,/med [0-9.]+ ms/); w=substr(line,RSTART+4,RLENGTH-7);
  match(line,/min [0-9.]+/); mn=substr(line,RSTART+4,RLENGTH-4);
  ee="-"; vt="-"; q="-";
  if (match(line,/StEe [0-9.]+/)) ee=substr(line,RSTART+5,RLENGTH-5);
  if (match(line,/StVt [0-9.]+/)) vt=substr(line,RSTART+5,RLENGTH-5);
  if (match(line,/Bvh8QueryBoth [0-9.]+/)) q=substr(line,RSTART+14,RLENGTH-14);
  print v"\t"sc"\t"be"\t"w"\t"mn"\t"ee"\t"vt"\t"q
}' "$1"
