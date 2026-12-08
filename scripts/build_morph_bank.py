import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.morph import build_bank
from urdu_gec.labels import suffix_rule
from urdu_gec.align import edit_units


def jl(p):
    with open(p, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


ap = argparse.ArgumentParser()
ap.add_argument("--tgt_ann", required=True); ap.add_argument("--pair_src_ann", required=True)
ap.add_argument("--pair_tgt_ann", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--min_lex_count", type=int, default=1)
a = ap.parse_args()
bank = build_bank(jl(a.tgt_ann), zip(jl(a.pair_src_ann), jl(a.pair_tgt_ann)), suffix_rule, edit_units, a.min_lex_count)
bank.save(a.out)
print(json.dumps(dict(lexicon=len(bank.lex), transition_keys=len(bank.trans), lm_tokens=bank.lm.N,
                      signatures=len(bank.lm.uni)), indent=1))
