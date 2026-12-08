from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from stanza_common import build_pipeline, iter_processed


def read_lines(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n")


def tokenize_file(nlp, input_path: str, output_path: str, batch_size: int):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    # tqdm wraps the iterator because Stanza's stream yields documents lazily.
    with open(output_path, "w", encoding="utf-8") as fout:
        for doc in tqdm(
            iter_processed(nlp, read_lines(input_path), batch_size=batch_size),
            desc=f"tokenize {Path(input_path).name}",
        ):
            # no_ssplit=True is used, so one document corresponds to one input
            # line. We still guard against an unexpected empty document.
            tokens = []
            for sent in doc.sentences:
                tokens.extend(w.text for w in sent.words)
            fout.write(" ".join(tokens).strip() + "\n")
            count += 1
    return count


def main():
    p = argparse.ArgumentParser(description="Strictly-offline Urdu Stanza tokenizer")
    p.add_argument("--src", required=True)
    p.add_argument("--tgt", required=True)
    p.add_argument("--src_out", required=True)
    p.add_argument("--tgt_out", required=True)
    p.add_argument("--stanza_dir", required=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    src_n = sum(1 for _ in read_lines(args.src))
    tgt_n = sum(1 for _ in read_lines(args.tgt))
    if src_n != tgt_n:
        raise ValueError(f"Parallel files have different line counts: src={src_n}, tgt={tgt_n}")

    nlp = build_pipeline(args.stanza_dir, use_gpu=not args.cpu, processors="tokenize,pos,lemma")
    n1 = tokenize_file(nlp, args.src, args.src_out, args.batch_size)
    n2 = tokenize_file(nlp, args.tgt, args.tgt_out, args.batch_size)
    if n1 != n2:
        raise RuntimeError(f"Tokenized line count mismatch: {n1} vs {n2}")
    print(f"Wrote {n1:,} tokenized parallel sentences.")


if __name__ == "__main__":
    main()
