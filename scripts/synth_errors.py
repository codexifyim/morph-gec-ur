import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.normalize import normalize, tokenize
from urdu_gec.align import edit_units
from urdu_gec.labels import suffix_rule

CLOSED = [
    ["ہے", "ہیں", "ہو", "ہوں", "ہوتا", "ہوتی", "ہوتے"],
    ["تھا", "تھی", "تھے", "تھیں"],
    ["کا", "کی", "کے"],
    ["نے", "کو", "سے", "میں", "پر"],
    ["رہا", "رہی", "رہے", "رہیں"],
    ["گا", "گی", "گے"],
    ["یہ", "وہ"], ["اس", "ان", "اُس"], ["میں", "ہم"], ["تم", "تو", "آپ"],
    ["ایک", "کوئی"], ["بھی", "ہی"], ["اور", "یا"], ["کہ", "کے"],
]
FUNC = sorted({w for g in CLOSED for w in g})


def mine_inverse_rules(src, tgt, min_freq):
    by_new = defaultdict(Counter)
    for s, t in zip(src, tgt):
        s, t = s.split(), t.split()
        for k, i1, i2, j1, j2 in edit_units(s, t):
            if k == "S":
                r = suffix_rule(s[i1], t[j1])
                if r:
                    by_new[r[1]][r[0]] += 1   # correct suffix -> erroneous suffix
    return {new: [(old, c) for old, c in cnt.items() if c >= min_freq]
            for new, cnt in by_new.items() if any(c >= min_freq for c in cnt.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True, help="one clean Urdu sentence per line")
    ap.add_argument("--real_src"); ap.add_argument("--real_tgt")
    ap.add_argument("--out_src", required=True); ap.add_argument("--out_tgt", required=True)
    ap.add_argument("--n_variants", type=int, default=2)
    ap.add_argument("--p_infl", type=float, default=0.10)
    ap.add_argument("--p_closed", type=float, default=0.08)
    ap.add_argument("--p_del", type=float, default=0.04)
    ap.add_argument("--p_ins", type=float, default=0.03)
    ap.add_argument("--p_space", type=float, default=0.03)
    ap.add_argument("--p_swap", type=float, default=0.02)
    ap.add_argument("--p_punct", type=float, default=0.10)
    ap.add_argument("--min_rule_freq", type=int, default=3)
    ap.add_argument("--seed", type=int, default=10)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    inv = {}
    if a.real_src:
        rs = [" ".join(tokenize(normalize(l))) for l in Path(a.real_src).read_text(encoding="utf-8").splitlines()]
        rt = [" ".join(tokenize(normalize(l))) for l in Path(a.real_tgt).read_text(encoding="utf-8").splitlines()]
        inv = mine_inverse_rules(rs, rt, a.min_rule_freq)
    print("inverse suffix rules for", len(inv), "correct-suffixes")
    close_of = defaultdict(list)
    for g in CLOSED:
        for w in g:
            close_of[w] += [x for x in g if x != w]
    st = Counter(); n_out = 0
    with open(a.out_src, "w", encoding="utf-8") as fs, open(a.out_tgt, "w", encoding="utf-8") as ft:
        for line in Path(a.clean).read_text(encoding="utf-8").splitlines():
            clean = tokenize(normalize(line))
            if not (4 <= len(clean) <= 100):
                continue
            for _ in range(a.n_variants):
                out = []
                i = 0
                while i < len(clean):
                    w = clean[i]
                    r = rng.random()
                    if w in close_of and r < a.p_closed:
                        out.append(rng.choice(close_of[w])); st["closed"] += 1
                    elif r < a.p_closed + a.p_infl:
                        cands = [(new, opts) for new, opts in inv.items() if w.endswith(new) and len(w) > len(new)]
                        if cands:
                            new, opts = rng.choice(cands)
                            old = rng.choices([o for o, _ in opts], weights=[c for _, c in opts])[0]
                            out.append(w[: len(w) - len(new)] + old); st["infl"] += 1
                        else:
                            out.append(w)
                    elif w in FUNC and r < a.p_closed + a.p_infl + a.p_del:
                        st["del"] += 1                       # drop token
                    elif r < a.p_closed + a.p_infl + a.p_del + a.p_ins and i > 0:
                        out.append(rng.choice(FUNC)); out.append(w); st["ins"] += 1
                    elif len(w) > 3 and r < a.p_closed + a.p_infl + a.p_del + a.p_ins + a.p_space:
                        k = rng.randint(1, len(w) - 1); out += [w[:k], w[k:]]; st["space_split"] += 1
                    else:
                        out.append(w)
                    i += 1
                # merge adjacent
                if len(out) > 3 and rng.random() < a.p_space:
                    k = rng.randrange(len(out) - 1)
                    out[k:k + 2] = [out[k] + out[k + 1]]; st["space_merge"] += 1
                if len(out) > 3 and rng.random() < a.p_swap:
                    k = rng.randrange(len(out) - 1); out[k], out[k + 1] = out[k + 1], out[k]; st["swap"] += 1
                if out and out[-1] == "۔" and rng.random() < a.p_punct:
                    out[-1] = "." if rng.random() < .5 else out[-1]
                    if out[-1] == "۔": out.pop()
                    st["punct"] += 1
                if out == clean:
                    continue
                fs.write(" ".join(out) + "\n"); ft.write(" ".join(clean) + "\n"); n_out += 1
    print("wrote", n_out, "synthetic pairs;", dict(st))


if __name__ == "__main__":
    main()
