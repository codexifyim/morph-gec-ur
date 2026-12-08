import argparse, json, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import score
from urdu_gec.align import edit_units
from urdu_gec.morph import MorphBank
from urdu_gec.rerank import Weights, KINDS, rerank_sentence, candidates


def read(p):
    L = Path(p).read_text(encoding="utf-8").split("\n")
    return L[:-1] if L and L[-1] == "" else L


def load_ann(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p else None


def run(S, topk, anns, bank, W):
    hyp = []
    for k, s in enumerate(S):
        toks = s.split()
        h, _, _ = rerank_sentence(toks, topk[k], anns[k] if anns else None, bank, W)
        hyp.append(" ".join(h))
    return hyp


def cand_recall(S, T, topk, min_prob):
    tot = hit = 0
    for k, (s, t) in enumerate(zip(S, T)):
        s, t = s.split(), t.split()
        gold = {(i1, i2, " ".join(t[j1:j2])) for _k, i1, i2, j1, j2 in edit_units(s, t)}
        have = {c.key for c in candidates(s, topk[k], min_prob)}
        tot += len(gold); hit += len(gold & have)
    return 100 * hit / max(tot, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--tgt", required=True)
    ap.add_argument("--topk", required=True); ap.add_argument("--ann"); ap.add_argument("--bank")
    ap.add_argument("--mode", choices=["gate", "paradigm", "featlm", "full"], default="full")
    ap.add_argument("--out", required=True); ap.add_argument("--max_sent", type=int, default=3000)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    S, T = read(a.src)[:a.max_sent], read(a.tgt)[:a.max_sent]
    topk = pickle.load(open(a.topk, "rb"))[:len(S)]
    anns = load_ann(a.ann); anns = anns[:len(S)] if anns else None
    bank = MorphBank.load(a.bank) if a.bank and a.mode != "gate" else None
    print(f"candidate recall@K (min_prob=0.01): {cand_recall(S, T, topk, 0.01):.1f}%")
    W = Weights(lam_m=0.0 if a.mode in ("gate", "paradigm") else 1.0, lam_p=0.0 if a.mode in ("gate", "featlm") else 0.5)
    ev = lambda W: score.score(S, run(S, topk, anns, bank, W), [T])["f05"]
    best = ev(W); print(f"init F0.5={best:.2f}")
    grid_b = [-1.0, -0.5, -0.25, 0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    for rnd in range(a.rounds):
        improved = False
        params = (["lam_m"] if a.mode in ("featlm", "full") else []) + (["lam_p"] if a.mode in ("paradigm", "full") else []) + list(KINDS)
        for p in params:
            grid = [0, .25, .5, 1, 2, 4] if p == "lam_m" else [0, .25, .5, 1, 2] if p == "lam_p" else grid_b
            for v in grid:
                W2 = Weights.from_json(W.to_json())
                if p in KINDS: W2.bias[p] = v
                else: setattr(W2, p, v)
                f = ev(W2)
                if f > best + 1e-6:
                    best, W, improved = f, W2, True
            print(f"round {rnd} {p}: F0.5={best:.2f}", flush=True)
        if not improved: break
    res = score.score(S, run(S, topk, anns, bank, W), [T])
    Path(a.out).write_text(json.dumps(dict(weights=W.to_json(), dev=res, mode=a.mode), indent=1), encoding="utf-8")
    print("BEST (dev):", res)
