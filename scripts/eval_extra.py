import argparse, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import score
from urdu_gec.align import edit_units


def read(p):
    L = Path(p).read_text(encoding="utf-8").split("\n")
    return L[:-1] if L and L[-1] == "" else L


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--hyp", required=True); ap.add_argument("--tgt", required=True)
ap.add_argument("--train_tgt", required=True, help="tokenised clean training targets (defines 'seen' forms)")
ap.add_argument("--json_out")
a = ap.parse_args()
S, H, T = read(a.src), read(a.hyp), read(a.tgt)
seen = {w for l in read(a.train_tgt) for w in l.split()}
res = {"overall": score.score(S, H, [T])}
idx = []
for k, (s, t) in enumerate(zip(S, T)):
    s, t = s.split(), t.split()
    if any(w not in seen for _k, i1, i2, j1, j2 in edit_units(s, t) for w in t[j1:j2]):
        idx.append(k)
if idx:
    res["unseen_form_subset"] = dict(score.score([S[i] for i in idx], [H[i] for i in idx], [[T[i] for i in idx]]), n=len(idx))
clean = [k for k in range(len(S)) if S[k] == T[k]]
res["false_alarm_rate_on_correct_sentences"] = dict(n=len(clean), pct=100 * sum(H[k] != S[k] for k in clean) / max(len(clean), 1))
tot, hit = Counter(), Counter()
for s, h, t in zip(S, H, T):
    s, h, t = s.split(), h.split(), t.split()
    he = score.edits(s, h)
    for kind, i1, i2, j1, j2 in edit_units(s, t):
        tot[kind] += 1; hit[kind] += (i1, i2, " ".join(t[j1:j2])) in he
res["recall_by_edit_type"] = {k: dict(n=tot[k], recall=100 * hit[k] / tot[k]) for k in tot}
print(json.dumps(res, indent=1, ensure_ascii=False))
if a.json_out: Path(a.json_out).write_text(json.dumps(res, indent=1), encoding="utf-8")
