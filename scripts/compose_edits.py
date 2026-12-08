import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.align import edit_units


def read(p):
    return [l for l in Path(p).read_text(encoding="utf-8").split("\n")[:-1]]


def spans(clean, err):
    """edits as (c1,c2,replacement_tokens) in CLEAN coordinates."""
    out = []
    for kind, i1, i2, j1, j2 in edit_units(clean, err):
        out.append((i1, i2, err[j1:j2]))
    return out


def overlaps(a, b):
    (a1, a2, _), (b1, b2, _) = a, b
    if a1 == a2 and b1 == b2:
        return a1 == b1
    return not (a2 < b1 or b2 < a1) if (a1 == a2 or b1 == b2) else not (a2 <= b1 or b2 <= a1)


def apply(clean, chosen):
    toks = clean[:]
    for c1, c2, rep in sorted(chosen, key=lambda e: (e[0], e[1]), reverse=True):
        toks[c1:c2] = rep
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--tgt", required=True)
    ap.add_argument("--out_src", required=True); ap.add_argument("--out_tgt", required=True)
    ap.add_argument("--report", default=None, help="hf_to_raw report.json -> k distribution from Gold dev")
    ap.add_argument("--per_group", type=int, default=2, help="composed sentences per clean sentence")
    ap.add_argument("--clean_frac", type=float, default=0.15, help="clean==clean pairs, as a fraction of output")
    ap.add_argument("--keep_singles", action="store_true", help="also keep the original single-error rows")
    ap.add_argument("--seed", type=int, default=10)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    probs = {1: .45, 2: .25, 3: .15, 4: .08, 5: .07}
    if a.report:
        gp = json.loads(Path(a.report).read_text(encoding="utf-8"))["gold"]["dev_edit_probs"]
        probs = {int(k): v for k, v in gp.items() if int(k) >= 1}
    ks, ws = list(probs), list(probs.values())

    S, T = read(a.src), read(a.tgt)
    assert len(S) == len(T)
    groups = defaultdict(list)
    for s, t in zip(S, T):
        groups[t].append(s)
    out, n_single, n_comp = [], 0, 0
    for t, errs in groups.items():
        clean = t.split()
        pool, seen = [], set()
        for e in errs:
            for sp in spans(clean, e.split()):
                key = (sp[0], sp[1], tuple(sp[2]))
                if key not in seen:
                    seen.add(key); pool.append(sp)
        if a.keep_singles:
            for e in errs:
                out.append((e, t)); n_single += 1
        if len(pool) < 2:
            if not a.keep_singles:
                for e in errs[:1]:
                    out.append((e, t)); n_single += 1
            continue
        for _ in range(a.per_group):
            k = min(rng.choices(ks, ws)[0], len(pool))
            rng.shuffle(pool)
            chosen = []
            for sp in pool:
                if all(not overlaps(sp, c) for c in chosen):
                    chosen.append(sp)
                if len(chosen) == k:
                    break
            if chosen:
                out.append((" ".join(apply(clean, chosen)), t)); n_comp += 1
    n_clean = int(a.clean_frac * len(out) / max(1e-9, 1 - a.clean_frac))
    tl = list(groups)
    for t in rng.sample(tl, min(n_clean, len(tl))):
        out.append((t, t))
    rng.shuffle(out)
    Path(a.out_src).write_text("".join(s + "\n" for s, _ in out), encoding="utf-8")
    Path(a.out_tgt).write_text("".join(t + "\n" for _, t in out), encoding="utf-8")
    print(json.dumps({"clean_sentences": len(groups), "singles": n_single, "composed": n_comp,
                      "clean_pairs": min(n_clean, len(tl)), "total": len(out), "k_probs": probs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
