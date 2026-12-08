import argparse, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.align import edit_units

SEPL, OPS = "SEPL|||SEPR", "SEPL__SEPR"


def read(p):
    L = Path(p).read_text(encoding="utf-8").split("\n")
    return L[:-1] if L and L[-1] == "" else L


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--tgt", required=True)
ap.add_argument("--tagged"); ap.add_argument("--vocab"); ap.add_argument("--show", type=int, default=8)
a = ap.parse_args()
S, T = read(a.src), read(a.tgt)
assert len(S) == len(T), f"LINE MISMATCH {len(S)} vs {len(T)} -> src/tgt are not aligned!"
hist, kinds, lens, worst = Counter(), Counter(), [], []
for s, t in zip(S, T):
    s, t = s.split(), t.split()
    u = edit_units(s, t)
    hist[min(len(u), 10)] += 1; lens.append(len(s))
    for k, *_ in u: kinds[k] += 1
    worst.append((len(u), len(u) / max(len(s), 1), s, t))
n = len(S); tot = sum(k * v for k, v in hist.items())
print(f"sentences={n}  identical={100*hist[0]/n:.1f}%  mean_len={sum(lens)/n:.1f} tokens")
print("edits/sentence histogram (10 = 10+):", dict(sorted(hist.items())))
print(f"~edits/sentence (capped)={tot/n:.2f}   edit-type mix:", dict(kinds))
print("  -> a clean one-error-per-row corpus should show mostly 0 or 1 edits. A fat tail means misaligned"
      " rows, spacing/tokenisation artefacts or multi-error sentences.")
worst.sort(key=lambda x: (-x[1], -x[0]))
for ne, ratio, s, t in worst[:a.show]:
    print(f"\n[{ne} edits, {ratio:.2f}/token]\nSRC: {' '.join(s)}\nTGT: {' '.join(t)}")
if a.tagged and a.vocab:
    voc = json.loads(Path(a.vocab).read_text(encoding="utf-8"))["label2id"]
    nonkeep = first_in = first_oov = extra_ops = 0; fam_oov = Counter()
    for line in open(a.tagged, encoding="utf-8"):
        for it in line.split():
            lab = it.split(SEPL, 1)[1]
            ops = lab.split(OPS)
            if ops[0] == "$KEEP": continue
            nonkeep += 1; extra_ops += len(ops) - 1
            if ops[0] in voc: first_in += 1
            else: first_oov += 1; fam_oov[ops[0].split("_")[0]] += 1
    print(f"\nLABEL CEILING on {a.tagged}:  non-KEEP words={nonkeep}")
    print(f"  first label in vocab: {100*first_in/max(nonkeep,1):.1f}%   -> OOV (unreachable): {100*first_oov/max(nonkeep,1):.1f}%  by family {dict(fam_oov)}")
    print(f"  2nd+ ops dropped by the loader: {extra_ops}  (fixed only by extra iterations)")
    print("  single-pass recall can never exceed the first number above.")
