#!/usr/bin/env bash
# STEP 1  data: HF parquet -> cleaned/split raw -> composed synthetic -> GECToR tags -> label vocab -> clean pool
source "$(dirname "$0")/common.sh"
echo "[1.1] convert + clean + group-aware split";  python scripts/hf_to_raw.py --synth "$SYNTH" --gold "$GOLD" --out_dir $R --seed 10 --max_synth $MAX_SYNTH
echo "[1.2] compose multi-error sentences"
if [[ "$NO_COMPOSE" == "1" ]]; then cp $R/synth.train.src.txt $R/synth.multi.src.txt; cp $R/synth.train.tgt.txt $R/synth.multi.tgt.txt
else python scripts/compose_edits.py --src $R/synth.train.src.txt --tgt $R/synth.train.tgt.txt --out_src $R/synth.multi.src.txt \
       --out_tgt $R/synth.multi.tgt.txt --report $R/report.json --per_group 2 --clean_frac 0.15 --keep_singles --seed 10; fi
SFX_MIN=5; [[ "$NO_SFX" == "1" ]] && SFX_MIN=1000000000
echo "[1.3] GECToR tags (suffix rules mined from synthetic train only)"
python scripts/prepare_data.py --src $R/synth.multi.src.txt --tgt $R/synth.multi.tgt.txt --out_dir $D --split train --train --min_sfx_freq $SFX_MIN --keep_identical_frac 1.0 --seed 10
for s in gold.dev gold.test synth.dev; do python scripts/prepare_data.py --src $R/$s.src.txt --tgt $R/$s.tgt.txt --out_dir $D --split $s --sfx_rules $D/sfx_rules.json; done
for k in 0 1 2 3 4; do python scripts/prepare_data.py --src $R/gold.fold$k.src.txt --tgt $R/gold.fold$k.tgt.txt --out_dir $D --split gold.fold$k --sfx_rules $D/sfx_rules.json; done
echo "[1.4] label vocab from SYNTHETIC tags only (rare lexical APPEND/REPLACE labels pruned)"
python scripts/build_label_vocab.py --tagged $D/train.tag.txt --out_dir $D/vocab --n_max_labels 10000 --min_freq 3 --min_freq_append 10 --min_freq_replace 5 \
    --model_id $MODEL --dev_tagged $D/gold.dev.tag.txt
echo "[1.5] clean pool for Gold-guided synthesis = unique CLEAN sides of synthetic train (no Gold text)"
sort -u $R/synth.train.tgt.txt > $D/clean_pool.txt; wc -l $D/clean_pool.txt
echo "STEP 1 done"
