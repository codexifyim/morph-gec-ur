import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy_stanza"))


def annotate(nlp, sents, chunk=256):
    out = []
    for s in range(0, len(sents), chunk):
        part = [x if x else ["."] for x in sents[s:s + chunk]]
        try:
            doc = nlp([list(x) for x in part]); ds = doc.sentences
            assert len(ds) == len(part)
        except Exception:
            ds = []
            for x in part:                       # slow, robust fallback
                try:
                    ds.append(nlp([list(x)]).sentences[0])
                except Exception:
                    ds.append(None)
        for toks, sent in zip(sents[s:s + chunk], ds):
            if sent is None or len(sent.words) != len(toks):
                out.append(dict(t=list(toks), l=list(toks), u=["X"] * len(toks), f=[""] * len(toks)))
            else:
                w = sent.words
                out.append(dict(t=list(toks), l=[x.lemma or x.text for x in w], u=[x.upos or "X" for x in w],
                                f=[x.feats or "" for x in w]))
    return out


def get_nlp(stanza_dir, gpu=True):
    from stanza_common import build_pipeline
    return build_pipeline(stanza_dir, use_gpu=gpu, processors="tokenize,pos,lemma", pretokenized=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stanza_dir", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    lines = Path(a.input).read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "": lines.pop()
    if a.limit: lines = lines[:a.limit]
    nlp = get_nlp(a.stanza_dir, not a.cpu)
    sents = [l.split() for l in lines]
    with open(a.out, "w", encoding="utf-8") as f:
        for s in range(0, len(sents), 5000):
            for r in annotate(nlp, sents[s:s + 5000]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{min(s + 5000, len(sents))}/{len(sents)}", flush=True)
