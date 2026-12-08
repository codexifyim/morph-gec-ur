#!/usr/bin/env bash

source "$(dirname "$0")/pipeline_script/common.sh"

bash pipeline_run/01_data.sh

FOLDS="0 1 2 3 4"

if [[ "${QUICK:-0}" == "1" ]]; then
    FOLDS="0"
    SEEDS="${SEEDS%% *}"
    export SEEDS
fi

for seed in $SEEDS; do
    SEED=$seed bash pipeline_script/02_stage1.sh

    for fold in $FOLDS; do
        K=$fold SEED=$seed bash pipeline_script/03_fold.sh
    done
done

if [[ $(echo "$SEEDS" | wc -w) -gt 1 ]]; then
    for fold in $FOLDS; do
        K=$fold bash pipeline_script/04_ensemble_fold.sh
    done
fi

if [[ "${QUICK:-0}" != "1" ]]; then
    bash pipeline_script/05_collect.sh
fi