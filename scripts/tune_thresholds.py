import argparse, itertools, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from transformers import AutoTokenizer
from gector import GECToR, EnsembleGECToR, predict
import score

ap = argparse.ArgumentParser()
ap.add_argument("--restore_dir", required=True, nargs="+")
ap.add_argument("--src", required=True); ap.add_argument("--tgt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--batch_size", type=int, default=64)
ap.add_argument("--kc", type=float, nargs="+", default=[-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4])
ap.add_argument("--mep", type=float, nargs="+", default=[0, 0.3, 0.5, 0.7])
ap.add_argument("--smooth", type=int, default=1, help="1 = average F0.5 over the 4-neighbourhood when selecting")
a = ap.parse_args()
models = [GECToR.from_pretrained(d).eval() for d in a.restore_dir]
if torch.cuda.is_available():
    models = [m.cuda() for m in models]
model = models[0] if len(models) == 1 else EnsembleGECToR(models)
tok = AutoTokenizer.from_pretrained(a.restore_dir[0])
rd = lambda p: Path(p).read_text(encoding="utf-8").split("\n")[:-1]
S, T = rd(a.src), rd(a.tgt)
rows = {}


def run(kc, mep, it):
    h = predict(model, tok, S, {}, {}, kc, mep, a.batch_size, it)
    r = score.score(S, h, [T]); r.update(kc=kc, mep=mep, n_iter=it); rows[(kc, mep, it)] = r
    print(f"kc={kc} mep={mep} it={it} P={r['precision']:.1f} R={r['recall']:.1f} F0.5={r['f05']:.2f}", flush=True)


for kc, mep in itertools.product(a.kc, a.mep):
    run(kc, mep, 3)


def smoothed(kc, mep):
    i, j = a.kc.index(kc), a.mep.index(mep)
    cells = [(i, j)] + ([(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] if a.smooth else [])
    v = [rows[(a.kc[x], a.mep[y], 3)]["f05"] for x, y in cells if 0 <= x < len(a.kc) and 0 <= y < len(a.mep)]
    return sum(v) / len(v)


bk, bm = max(itertools.product(a.kc, a.mep), key=lambda t: smoothed(*t))
for it in (1, 2, 4):
    run(bk, bm, it)
best = max((r for r in rows.values() if r["kc"] == bk and r["mep"] == bm), key=lambda r: r["f05"])
Path(a.out).write_text(json.dumps({"best": best, "all": list(rows.values())}, indent=1), encoding="utf-8")
print("BEST (dev):", best)
