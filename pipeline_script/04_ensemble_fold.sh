#!/usr/bin/env bash

source "$(dirname "$0")/common.sh"; K=${K:?}; dv=$(((K + 1) % 5)); M=(); for s in $SEEDS; do M+=($OUT/s$s/fold$K/stage3/best); done
mkdir -p $OUT/ens/fold$K; tune_predict ens $K $dv $OUT/ens/fold$K/pred.s3.txt "${M[@]}"
