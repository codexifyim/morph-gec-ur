# shared settings for the v3 pipeline  (source this file; override any variable from the shell)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1} HF_DATASETS_OFFLINE=1
SYNTH=""          
GOLD=""
MODEL=""             
TAG=${TAG:-v3_base}
R=${R:-data/raw_v3}; D=${D:-data/prep_v3}; OUT=${OUT:-outputs/$TAG}
# SEEDS=${SEEDS:-"10 11 12"}                            # seeds for the ensemble row; first seed = single-model rows
SEEDS=${SEEDS:-"10"}                                    # seeds for the ensemble row; first seed = single-model rows
NGPU=${NGPU:-1}                                         # processes for accelerate (stage 1 / 2)
MAX_SYNTH=${MAX_SYNTH:-600000}
GG_N=${GG_N:-200000}                                    # Gold-guided synthetic pairs per fold
FAM=${FAM:-0.3}                                         # aux edit-family loss weight (0 = off)
KEEPW=${KEEPW:-1.0}                                     # $KEEP CE weight (e.g. 0.5 = more recall)
NO_SFX=${NO_SFX:-0}; NO_COMPOSE=${NO_COMPOSE:-0}; GG=${GG:-1}
if [[ "$MODEL" == *base* ]]; then LR1=${LR1:-1e-5}; BS=${BS:-16}; ACC=${ACC:-16}; else LR1=${LR1:-2e-5}; BS=${BS:-32}; ACC=${ACC:-8}; fi
E1=${E1:-6}                                          # stage-1 epochs (1 cold + rest warm)
mkdir -p "$R" "$D" "$OUT/rows"
LAUNCH="accelerate launch --num_processes $NGPU"
tune_predict () {   # tune_predict <label> <fold> <dev_fold> <out_pred> <restore_dir...>
  local label=$1 k=$2 dv=$3 out=$4; shift 4
  python scripts/tune_thresholds.py --restore_dir "$@" --src $D/gold.fold$dv.src.txt --tgt $D/gold.fold$dv.tgt.txt --out $out.tuning.json
  read KC MEP IT < <(python -c "import json;b=json.load(open('$out.tuning.json'))['best'];print(b['kc'],b['mep'],b['n_iter'])")
  python scripts/predict_urdu.py --input $D/gold.fold$k.src.txt --restore_dir "$@" --out $out --keep_confidence $KC --min_error_prob $MEP --n_iteration $IT
}
