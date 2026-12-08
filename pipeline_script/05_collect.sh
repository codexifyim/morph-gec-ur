#!/usr/bin/env bash

source "$(dirname "$0")/common.sh"; S0=$(echo $SEEDS | awk '{print $1}')
cat_folds () { local out=$1 pat=$2; : > $out; for k in 0 1 2 3 4; do cat $(printf "$pat" $k) >> $out; done; }
: > $OUT/cv.src; : > $OUT/cv.tgt; for k in 0 1 2 3 4; do cat $D/gold.fold$k.src.txt >> $OUT/cv.src; cat $D/gold.fold$k.tgt.txt >> $OUT/cv.tgt; done
row () { local name=$1 pat=$2; [[ -f $(printf "$pat" 0) ]] || { echo "skip $name"; return; }
  cat_folds $OUT/cv.$name.pred "$pat"; python scripts/score.py --src $OUT/cv.src --hyp $OUT/cv.$name.pred --tgt $OUT/cv.tgt --json_out $OUT/rows/$name.json --name $name | tee $OUT/rows/$name.txt; }
row s1  "$OUT/s$S0/fold%d/pred.s1.txt"
row s2  "$OUT/s$S0/fold%d/pred.s2.txt"
row s3  "$OUT/s$S0/fold%d/pred.s3.txt"
row ens "$OUT/ens/fold%d/pred.s3.txt"
BEST=ens; [[ -f $OUT/rows/ens.json ]] || BEST=s3
python scripts/analyze_errors.py --src $OUT/cv.src --tgt $OUT/cv.tgt --hyp $OUT/cv.$BEST.pred --json_out $OUT/rows/error_analysis.json || true
[[ -f $OUT/rows/s1.json && -f $OUT/rows/$BEST.json ]] && python scripts/bootstrap_sig.py $OUT/rows/s1.json $OUT/rows/$BEST.json | tee $OUT/rows/sig_s1_vs_$BEST.txt
python scripts/m2_export.py --src $OUT/cv.src --tgt $OUT/cv.tgt --out $OUT/cv.gold.m2
[[ -f $OUT/cv.$BEST.pred ]] && python scripts/m2_export.py --src $OUT/cv.src --tgt $OUT/cv.$BEST.pred --out $OUT/cv.hyp.m2
python scripts/make_tables.py --rows $OUT/rows --out_dir paper/tables || true
echo "STEP 5 done. Official-metric check:  python m2scorer.py $OUT/cv.hyp.m2 $OUT/cv.gold.m2"
