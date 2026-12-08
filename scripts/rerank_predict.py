import argparse, json, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from urdu_gec.morph import MorphBank
from urdu_gec.rerank import Weights, rerank_sentence

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True); ap.add_argument("--out", required=True); ap.add_argument("--weights", required=True)
ap.add_argument("--bank"); ap.add_argument("--topk"); ap.add_argument("--ann")
ap.add_argument("--restore_dir"); ap.add_argument("--stanza_dir"); ap.add_argument("--passes", type=int, default=1)
a = ap.parse_args()
W = Weights.from_json(json.loads(Path(a.weights).read_text(encoding="utf-8"))["weights"])
bank = MorphBank.load(a.bank) if a.bank else None
lines = Path(a.input).read_text(encoding="utf-8").split("\n")
if lines and lines[-1] == "": lines.pop()
cur = [l.split() for l in lines]
model = tok = nlp = None
if not a.topk or a.passes > 1:
    import torch
    from transformers import AutoTokenizer
    from gector import GECToR
    model = GECToR.from_pretrained(a.restore_dir).eval(); tok = AutoTokenizer.from_pretrained(a.restore_dir)
    if torch.cuda.is_available(): model.cuda()
if a.stanza_dir:
    from stanza_annotate import get_nlp, annotate
    nlp = get_nlp(a.stanza_dir)

for p in range(a.passes):
    todo = list(range(len(cur))) if p == 0 else [i for i in range(len(cur)) if changed[i]]
    if not todo: break
    if p == 0 and a.topk:
        topk = pickle.load(open(a.topk, "rb"))
    else:
        from gector.topk import predict_topk
        part = predict_topk(model, tok, [cur[i] for i in todo]); topk = [None] * len(cur)
        for i, t in zip(todo, part): topk[i] = t
    if p == 0 and a.ann:
        anns = [json.loads(l) for l in open(a.ann, encoding="utf-8") if l.strip()]
    elif nlp is not None:
        part = annotate(nlp, [cur[i] for i in todo]); anns = [None] * len(cur)
        for i, r in zip(todo, part): anns[i] = r
    else:
        anns = [None] * len(cur)
    changed = [False] * len(cur)
    for i in todo:
        h, _, _ = rerank_sentence(cur[i], topk[i], anns[i], bank, W)
        changed[i] = h != cur[i]; cur[i] = h
Path(a.out).write_text("\n".join(" ".join(t) for t in cur) + "\n", encoding="utf-8")
print("wrote", a.out)
