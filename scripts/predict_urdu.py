import argparse, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer
from gector import GECToR, EnsembleGECToR, predict

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--restore_dir", required=True, nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--keep_confidence", type=float, default=0.0)
ap.add_argument("--min_error_prob", type=float, default=0.0)
ap.add_argument("--n_iteration", type=int, default=3)
ap.add_argument("--batch_size", type=int, default=64)
a = ap.parse_args()
models = [GECToR.from_pretrained(d).eval() for d in a.restore_dir]
if torch.cuda.is_available():
    models = [m.cuda() for m in models]
model = models[0] if len(models) == 1 else EnsembleGECToR(models)
tok = AutoTokenizer.from_pretrained(a.restore_dir[0])
srcs = Path(a.input).read_text(encoding="utf-8").split("\n")
if srcs and srcs[-1] == "":
    srcs.pop()
out = predict(model, tok, srcs, {}, {}, a.keep_confidence, a.min_error_prob, a.batch_size, a.n_iteration)
Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
