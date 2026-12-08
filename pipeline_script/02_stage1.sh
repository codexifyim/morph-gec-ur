#!/usr/bin/env bash

source "$(dirname "$0")/common.sh"; SEED=${SEED:-10}
$LAUNCH train_urdu.py --train_file $D/train.tag.txt --valid_file $D/synth.dev.tag.txt --dev_src $D/synth.dev.src.txt --dev_tgt $D/synth.dev.tgt.txt \
  --restore_vocab $D/vocab/config.json --model_id $MODEL --save_dir $OUT/s$SEED/stage1 --n_epochs $E1 --n_cold_epochs 1 \
  --lr $LR1 --batch_size $BS --accumulation $ACC --fam_loss_weight $FAM --keep_weight $KEEPW --seed $SEED
echo "STEP 2 done -> $OUT/s$SEED/stage1/best"
