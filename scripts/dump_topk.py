import argparse, pickle, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer
from gector import GECToR
from gector.topk import predict_topk

ap = argparse.ArgumentParser()
ap.add_argument("--restore_dir", required=True)
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=5)
ap.add_argument("--batch_size", type=int, default=128)
a = ap.parse_args()
model = GECToR.from_pretrained(a.restore_dir).eval()
tok = AutoTokenizer.from_pretrained(a.restore_dir)
if torch.cuda.is_available():
    model.cuda()
lines = Path(a.input).read_text(encoding="utf-8").split("\n")
if lines and lines[-1] == "":
    lines.pop()
sents = [l.split() for l in lines]
pickle.dump(predict_topk(model, tok, sents, a.K, a.batch_size), open(a.out, "wb"))
print("saved", a.out, len(sents))
