#!/bin/bash
# ab_summ.sh <log> : prints median (min..max) over trials for whole-med, EE, VT, BVHq per variant/scene/backend
P=$(dirname $0)/ab_parse.sh
$P "$1" | awk -F'\t' '{for(c=4;c<=8;c++) if($c!="-") print $2"\t"$3"\t"$1"\t"c"\t"$c}' | sort -t$'\t' -k1,1 -k2,2 -k3,3 -k4,4n -k5,5g | awk -F'\t' '
function flush(){ if(n>0){ m=v[int((n+1)/2)]; out[key]=sprintf("%.4f(%.3f-%.3f)",m,v[1],v[n]); } n=0 }
{ k=$1"\t"$2"\t"$3"\t"$4; if(k!=key){flush(); key=k} v[++n]=$5 }
END{ flush(); for(k in out){split(k,a,"\t"); g=a[1]"\t"a[2]"\t"a[3]; name=(a[4]==4?"whole":a[4]==5?"wmin":a[4]==6?"EE":a[4]==7?"VT":"BVHq"); row[g]=row[g]" "name"="out[k]} for(g in row) print g"\t"row[g] }' | sort
