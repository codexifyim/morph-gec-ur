#!/usr/bin/env bash

source "$(dirname "$0")/common.sh"; K=${K:?set K=0..4}; SEED=${SEED:-10}
dv=$(((K + 1) % 5)); F=$OUT/s$SEED/fold$K; mkdir -p $F
trs=(); for j in 0 1 2 3 4; do [[ $j != $K && $j != $dv ]] && trs+=($j); done
TS=(); TT=(); TG=(); for j in "${trs[@]}"; do TS+=($D/gold.fold$j.src.txt); TT+=($D/gold.fold$j.tgt.txt); TG+=($D/gold.fold$j.tag.txt); done
cat "${TG[@]}" > $F/gold_train.tag.txt
DEV="--valid_file $D/gold.fold$dv.tag.txt --dev_src $D/gold.fold$dv.src.txt --dev_tgt $D/gold.fold$dv.tgt.txt"
PREV=$OUT/s$SEED/stage1/best
tune_predict s1 $K $dv $F/pred.s1.txt $PREV                                   # zero-shot row (thresholds on dev fold)
if [[ "$GG" == "1" ]]; then
  echo "[3.1] mine confusions from TRAINING folds ${trs[*]} only"
  python scripts/mine_confusions.py --src "${TS[@]}" --tgt "${TT[@]}" --out $F/conf.json
  echo "[3.2] Gold-guided synthetic errors on clean pool"
  python scripts/synth_gold_guided.py --clean $D/clean_pool.txt --conf $F/conf.json --out_src $F/gg.raw.src --out_tgt $F/gg.raw.tgt --n $GG_N --seed $((SEED + K))
  python scripts/prepare_data.py --src $F/gg.raw.src --tgt $F/gg.raw.tgt --out_dir $F --split gg --train --sfx_rules $D/sfx_rules.json --keep_identical_frac 1.0 --seed $SEED
  shuf -n $((GG_N / 2)) --random-source=<(yes $SEED) $D/train.tag.txt > $F/replay.tag.txt     # replay 50% original synthetic: avoid forgetting
  cat $F/gg.tag.txt $F/replay.tag.txt | shuf --random-source=<(yes $SEED) > $F/stage2_train.tag.txt
  echo "[3.3] stage 2: continue on Gold-guided synthetic"
  $LAUNCH train_urdu.py --train_file $F/stage2_train.tag.txt $DEV --restore_dir $PREV --save_dir $F/stage2 \
    --n_epochs 2 --n_cold_epochs 0 --lr $(python -c "print(float('$LR1')/2)") --batch_size $BS --accumulation $ACC --patience 2 --seed $SEED
  PREV=$F/stage2/best
  tune_predict s2 $K $dv $F/pred.s2.txt $PREV
fi
echo "[3.4] stage 3: fine-tune on gold training folds"
$LAUNCH train_urdu.py --train_file $F/gold_train.tag.txt $DEV --restore_dir $PREV --save_dir $F/stage3 \
  --n_epochs 8 --n_cold_epochs 0 --lr 1e-5 --warmup_ratio 0.1 --patience 3 --batch_size 16 --accumulation 2 --seed $SEED
tune_predict s3 $K $dv $F/pred.s3.txt $F/stage3/best
echo "STEP 3 fold $K seed $SEED done"
