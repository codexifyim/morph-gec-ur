from __future__ import annotations

import argparse
from pathlib import Path

from stanza_common import build_pipeline


def main():
    p = argparse.ArgumentParser(description="Fail-fast check that the Urdu Stanza pipeline can load offline")
    p.add_argument("--stanza_dir", required=True)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    nlp = build_pipeline(args.stanza_dir, use_gpu=not args.cpu, processors="tokenize,pos,lemma")
    doc = nlp("یہ ایک آزمائشی جملہ ہے۔")
    print("Offline Stanza OK")
    for sent in doc.sentences:
        print("TOKENS:", " ".join(w.text for w in sent.words))
        print("UPOS:", " ".join((w.upos or "_") for w in sent.words))
        print("FEATS:", " ".join((w.feats or "_") for w in sent.words))


if __name__ == "__main__":
    main()
