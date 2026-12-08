import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.align import edit_units


def edits(src, hyp):
    return {(i1, i2, " ".join(hyp[j1:j2])) for _k, i1, i2, j1, j2 in edit_units(src, hyp)}


def prf(tp, fp, fn, beta=0.5):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    b2 = beta * beta
    f = (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0
    return p, r, f


def score(src_l, hyp_l, refs_l, per_sentence=None):
    tp = fp = fn = em = over = n = 0
    for k, (s, h) in enumerate(zip(src_l, hyp_l)):
        s, h = s.split(), h.split()
        he = edits(s, h)
        best = None
        for refs in refs_l:
            g = edits(s, refs[k].split())
            t, f_p, f_n = len(he & g), len(he - g), len(g - he)
            cand = (prf(t, f_p, f_n)[2] if (t + f_p + f_n) else 1.0, t, f_p, f_n, refs[k].split() == h)
            if best is None or cand[0] > best[0]:
                best = cand
        _, t, f_p, f_n, ex = best
        tp += t; fp += f_p; fn += f_n; em += ex; n += 1
        if per_sentence is not None:
            per_sentence.append((t, f_p, f_n, int(ex)))
        over += int(bool(he) and f_p > 0 and t == 0)
    p, r, f = prf(tp, fp, fn)
    return dict(sentences=n, tp=tp, fp=fp, fn=fn, precision=100 * p, recall=100 * r,
                f05=100 * f, exact_match=100 * em / max(n, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--hyp", required=True)
    ap.add_argument("--tgt", required=True, nargs="+")
    ap.add_argument("--json_out", default=None)
    ap.add_argument("--name", default="")
    a = ap.parse_args()

    def rd(p):  # drop ONLY the empty string produced by the final newline (v2 counted it as a sentence)
        L = Path(p).read_text(encoding="utf-8").split("\n")
        return L[:-1] if L and L[-1] == "" else L

    S, H = rd(a.src), rd(a.hyp)
    R = [rd(t) for t in a.tgt]
    n = min(len(S), len(H), *[len(r) for r in R])
    if len({len(S), len(H)} | {len(r) for r in R}) > 1:  # tolerate trailing newline only
        S, H, R = S[:n], H[:n], [r[:n] for r in R]
    ps = []
    res = score(S, H, R, ps)
    if a.json_out:
        import json
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps({"name": a.name, **res, "per_sentence": ps}), encoding="utf-8")
    print("  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items()))


if __name__ == "__main__":
    main()
