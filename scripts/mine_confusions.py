import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.align import edit_units
from urdu_gec.labels import suffix_rule


def mine(src_lines, tgt_lines):
    sub, sfx, missing, extra, kh = defaultdict(Counter), defaultdict(Counter), Counter(), defaultdict(Counter), Counter()
    for s, t in zip(src_lines, tgt_lines):
        a, b = s.split(), t.split()
        units = edit_units(a, b)
        kh[min(len(units), 6)] += 1
        for kind, i1, i2, j1, j2 in units:
            if kind == "S":
                sub[b[j1]][a[i1]] += 1
                r = suffix_rule(a[i1], b[j1])
                if r:
                    sfx[r[1]][r[0]] += 1
            elif kind == "I":
                missing[b[j1]] += 1
            elif kind == "D":
                extra[a[i1 - 1] if i1 > 0 else "<s>"][a[i1]] += 1
    n = sum(kh.values())
    return {"sub": {k: dict(v) for k, v in sub.items()}, "sfx": {k: dict(v) for k, v in sfx.items()},
            "missing": dict(missing), "extra": {k: dict(v) for k, v in extra.items()},
            "k_hist": {str(k): v / n for k, v in sorted(kh.items())}, "n_sentences": n}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True); ap.add_argument("--tgt", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = lambda fs: [l for f in fs for l in Path(f).read_text(encoding="utf-8").split("\n")[:-1]]
    c = mine(rd(a.src), rd(a.tgt))
    Path(a.out).write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    print(f"mined from {c['n_sentences']} sentences: {len(c['sub'])} correct words w/ confusions, "
          f"{len(c['sfx'])} suffix targets, {len(c['missing'])} missing-word types, k_hist={c['k_hist']}")
