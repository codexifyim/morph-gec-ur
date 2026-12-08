import argparse, json, random, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.normalize import normalize, tokenize
from urdu_gec.labels import encode_sentence, apply_full, suffix_rule, START
from urdu_gec.align import edit_units

SEPL, OPS = "SEPL|||SEPR", "SEPL__SEPR"


def read(p):
    return Path(p).read_text(encoding="utf-8").split("\n")[:-1] if Path(p).read_text(encoding="utf-8").endswith("\n") else Path(p).read_text(encoding="utf-8").split("\n")


def load_pairs(src, tgt, norm):
    S, T = read(src), read(tgt)
    assert len(S) == len(T), f"line mismatch {len(S)} vs {len(T)}"
    out = []
    for s, t in zip(S, T):
        out.append((tokenize(normalize(s, **norm)), tokenize(normalize(t, **norm))))
    return out


def mine_suffix_rules(pairs, min_freq):
    c = Counter()
    for s, t in pairs:
        for k, i1, i2, j1, j2 in edit_units(s, t):
            if k == "S":
                r = suffix_rule(s[i1], t[j1])
                if r: c[r] += 1
    return {r for r, n in c.items() if n >= min_freq}, c


def fmt(src, ops):
    toks = [START] + src
    return " ".join(t + SEPL + (OPS.join(o) if o else "$KEEP") for t, o in zip(toks, ops))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--tgt", required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--train", action="store_true", help="train mode: mine rules, subsample identical")
    ap.add_argument("--sfx_rules", default=None, help="json from train split (dev/test)")
    ap.add_argument("--min_sfx_freq", type=int, default=3)
    ap.add_argument("--keep_identical_frac", type=float, default=0.3)
    ap.add_argument("--max_tokens", type=int, default=150)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--no_strip_diacritics", action="store_true")
    a = ap.parse_args()
    norm = dict(strip_diacritics=not a.no_strip_diacritics)
    rng = random.Random(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(a.src, a.tgt, norm)

    if a.train and not a.sfx_rules:   # v3: --train together with --sfx_rules = filter like train but REUSE the global rules
        rules, counts = mine_suffix_rules(pairs, a.min_sfx_freq)
        (out / "sfx_rules.json").write_text(json.dumps(sorted(f"{o}>{n}" for o, n in rules), ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        rules = {tuple(r.split(">", 1)) for r in json.loads(Path(a.sfx_rules).read_text(encoding="utf-8"))}

    st, kept, bad = Counter(), 0, 0
    with open(out / f"{a.split}.src.txt", "w", encoding="utf-8") as fs, \
         open(out / f"{a.split}.tgt.txt", "w", encoding="utf-8") as ft, \
         open(out / f"{a.split}.tag.txt", "w", encoding="utf-8") as fg:
        for s, t in pairs:
            if not s or not t:
                st["empty"] += 1; continue
            if a.train:
                if len(s) > a.max_tokens or len(t) > a.max_tokens:
                    st["too_long"] += 1; continue
                if s == t and rng.random() > a.keep_identical_frac:
                    st["identical_dropped"] += 1; continue
            ops, c = encode_sentence(s, t, rules)
            if apply_full(s, ops) != t:
                bad += 1
                if not a.train:    # never lose eval lines: write empty tags
                    ops = [[] for _ in ops]
                else:
                    continue
            st.update(c); st["sentences"] += 1; st["identical_kept"] += int(s == t)
            fs.write(" ".join(s) + "\n"); ft.write(" ".join(t) + "\n"); fg.write(fmt(s, ops) + "\n")
            kept += 1
    st["encoder_roundtrip_failures"] = bad
    (out / f"{a.split}.stats.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    print(a.split, dict(st))


if __name__ == "__main__":
    main()
