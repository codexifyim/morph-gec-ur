from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from difflib import SequenceMatcher

from tqdm import tqdm

from stanza_common import build_pipeline, iter_processed, morph_signature


def count_lines(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def iter_lines(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n")


def annotate_lines(nlp, lines, batch_size):
    for doc in iter_processed(nlp, lines, batch_size=batch_size):
        words = []
        for sent in doc.sentences:
            words.extend(sent.words)
        yield words


def main():
    p = argparse.ArgumentParser(description="Build a compact Urdu verb-form dictionary from parallel data.")
    p.add_argument("--src", required=True, help="Tokenized erroneous source file")
    p.add_argument("--tgt", required=True, help="Tokenized correct target file")
    p.add_argument("--stanza_dir", required=True)
    p.add_argument("--out", required=True, help="GECToR verb-form-vocab.txt")
    p.add_argument("--meta_out", help="Optional JSON statistics")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--min_freq", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    src_n = count_lines(args.src)
    tgt_n = count_lines(args.tgt)
    if src_n != tgt_n:
        raise ValueError(f"Parallel files have different lengths: {src_n} vs {tgt_n}")

    nlp = build_pipeline(
        args.stanza_dir,
        use_gpu=not args.cpu,
        processors="tokenize,pos,lemma",
        pretokenized=True,
        no_ssplit=True,
    )

    # First annotate all source and target lines in batches. We keep only the
    # Word objects for the current aligned pair to avoid storing the corpus.
    src_docs = iter_processed(nlp, iter_lines(args.src), batch_size=args.batch_size)
    tgt_docs = iter_processed(nlp, iter_lines(args.tgt), batch_size=args.batch_size)

    pair_counter: Counter[tuple[str, str, str, str]] = Counter()
    source_pair_targets: defaultdict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    candidate_examples: list[dict] = []
    seen_examples = 0

    for idx, (sd, td) in enumerate(
        tqdm(zip(src_docs, tgt_docs), total=src_n, desc="build Urdu verb vocab"), start=1
    ):
        sw = [w for sent in sd.sentences for w in sent.words]
        tw = [w for sent in td.sentences for w in sent.words]
        s_tokens = [w.text for w in sw]
        t_tokens = [w.text for w in tw]
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, s_tokens, t_tokens, autojunk=False).get_opcodes():
            if tag != "replace" or (i2 - i1) != 1 or (j2 - j1) != 1:
                continue
            s = sw[i1]
            t = tw[j1]
            if s.text == t.text:
                continue
            if (s.upos or "_") != "VERB" or (t.upos or "_") != "VERB":
                continue
            slemma = (s.lemma or "_").strip()
            tlemma = (t.lemma or "_").strip()
            if slemma != tlemma or slemma == "_":
                continue
            ssig = morph_signature(s)
            tsig = morph_signature(t)
            if ssig == tsig:
                continue
            key = (s.text, t.text, ssig, tsig)
            pair_counter[key] += 1
            source_pair_targets[(s.text, ssig, tsig)][t.text] += 1
            if len(candidate_examples) < 50:
                candidate_examples.append({
                    "line": idx,
                    "source": s.text,
                    "target": t.text,
                    "lemma": slemma,
                    "source_signature": ssig,
                    "target_signature": tsig,
                })
        seen_examples += 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # GECToR's loader expects exactly one underscore between source and target
    # signatures and exactly one colon separating words from tags.
    # For deterministic decoding, keep the most frequent target for a
    # (source-word, source-features, target-features) key.
    records = []
    for key, freq in pair_counter.items():
        s, t, ssig, tsig = key
        if freq < args.min_freq:
            continue
        best_t, best_freq = source_pair_targets[(s, ssig, tsig)].most_common(1)[0]
        if best_t != t:
            continue
        records.append((freq, s, t, ssig, tsig))

    records.sort(key=lambda x: (-x[0], x[1], x[3], x[4], x[2]))
    with open(out_path, "w", encoding="utf-8") as f:
        for freq, s, t, ssig, tsig in records:
            f.write(f"{s}_{t}:{ssig}_{tsig}\n")

    meta = {
        "selected_features": ["Number", "Gender", "VerbForm"],
        "min_freq": args.min_freq,
        "raw_candidate_types": len(pair_counter),
        "retained_entries": len(records),
        "total_retained_occurrences": int(sum(x[0] for x in records)),
        "examples": candidate_examples,
        "n_sentences": seen_examples,
    }
    if args.meta_out:
        Path(args.meta_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.meta_out).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(records):,} Urdu verb transforms to {out_path}")


if __name__ == "__main__":
    main()
