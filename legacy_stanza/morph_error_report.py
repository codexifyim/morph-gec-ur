from __future__ import annotations

import argparse
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from stanza_common import build_pipeline, iter_processed, morph_signature, parse_feats


def collect(nlp, lines, batch_size):
    for doc in iter_processed(nlp, lines, batch_size=batch_size):
        yield [w for sent in doc.sentences for w in sent.words]


def main():
    p = argparse.ArgumentParser(description="Stanza-based morphology statistics for Urdu GEC parallel data")
    p.add_argument("--src", required=True)
    p.add_argument("--tgt", required=True)
    p.add_argument("--stanza_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    def count(path):
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    def lines(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                yield line.rstrip("\n")
    src_n = count(args.src); tgt_n = count(args.tgt)
    if src_n != tgt_n:
        raise ValueError(f"Parallel files have different lengths: {src_n} vs {tgt_n}")

    nlp = build_pipeline(args.stanza_dir, use_gpu=not args.cpu,
                         processors="tokenize,pos,lemma", pretokenized=True, no_ssplit=True)
    src_docs = collect(nlp, lines(args.src), args.batch_size)
    tgt_docs = collect(nlp, lines(args.tgt), args.batch_size)

    by_upos = Counter()
    by_feature = Counter()
    verb_feature_changes = Counter()
    edit_counts = Counter()
    total = 0

    for sd, td in zip(src_docs, tgt_docs):
        total += 1
        s = [w.text for w in sd]
        t = [w.text for w in td]
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, s, t, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            edit_counts[tag] += 1
            if tag != "replace" or i2 - i1 != 1 or j2 - j1 != 1:
                continue
            sw, tw = sd[i1], td[j1]
            if sw.text == tw.text:
                continue
            if sw.upos == tw.upos and sw.upos not in (None, "_"):
                by_upos[sw.upos] += 1
            sf = parse_feats(sw.feats)
            tf = parse_feats(tw.feats)
            changed = []
            for f in ("Number", "Gender", "VerbForm"):
                if sf.get(f, "_") != tf.get(f, "_"):
                    changed.append(f)
            for f in changed:
                by_feature[f] += 1
            if sw.upos == "VERB" and tw.upos == "VERB" and (sw.lemma or "_") == (tw.lemma or "_"):
                verb_feature_changes[" + ".join(changed) if changed else "same"] += 1

    result = {
        "sentences": total,
        "edit_opcodes": dict(edit_counts),
        "same_upos_replacements": dict(by_upos),
        "morph_feature_changes": dict(by_feature),
        "same_lemma_verb_feature_changes": dict(verb_feature_changes),
        "selected_features": ["UPOS", "Number", "Gender", "VerbForm"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
