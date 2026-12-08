import argparse, json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.align import edit_units
from urdu_gec.labels import suffix_rule
import importlib.util
_sp = importlib.util.spec_from_file_location('families', Path(__file__).resolve().parents[1] / 'src/gector/families.py')
_m = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_m)
PUNCT, FUNC = _m.PUNCT, _m.FUNC
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--tgt", required=True); ap.add_argument("--hyp", required=True)
ap.add_argument("--json_out", default=None)
a = ap.parse_args()
rd = lambda p: Path(p).read_text(encoding="utf-8").split("\n")[:-1]


def cat(kind, sw, tw):
    if kind in ("I", "D"):
        w = tw if kind == "I" else sw
        base = "PUNCT" if w in PUNCT else ("FUNC" if w in FUNC else "WORD")
        return f"{'INS' if kind == 'I' else 'DEL'}-{base}"
    if kind == "S":
        if sw in PUNCT or tw in PUNCT:
            return "SUB-PUNCT"
        if sw in FUNC or tw in FUNC:
            return "SUB-FUNC"
        return "SUB-INFL" if suffix_rule(sw, tw) else "SUB-LEX"
    return kind


def edits(s, t):
    out = {}
    for k, i1, i2, j1, j2 in edit_units(s, t):
        out[(i1, i2, " ".join(t[j1:j2]))] = cat(k, " ".join(s[i1:i2]), " ".join(t[j1:j2]))
    return out


c = defaultdict(lambda: [0, 0, 0])
for s, t, h in zip(rd(a.src), rd(a.tgt), rd(a.hyp)):
    s, t, h = s.split(), t.split(), h.split()
    g, p = edits(s, t), edits(s, h)
    for e, k in g.items():
        c[k][0 if e in p else 2] += 1
    for e, k in p.items():
        if e not in g:
            c[k][1] += 1
rows = {}
print(f"{'category':12s} {'gold':>5s} {'TP':>5s} {'FP':>5s} {'P':>6s} {'R':>6s} {'F0.5':>6s}")
for k, (tp, fp, fn) in sorted(c.items(), key=lambda x: -(x[1][0] + x[1][2])):
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    F = 1.25 * P * R / (0.25 * P + R) if P + R else 0.0
    rows[k] = dict(gold=tp + fn, tp=tp, fp=fp, precision=100 * P, recall=100 * R, f05=100 * F)
    print(f"{k:12s} {tp+fn:5d} {tp:5d} {fp:5d} {100*P:6.1f} {100*R:6.1f} {100*F:6.1f}")
if a.json_out:
    Path(a.json_out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
