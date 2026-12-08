import json, random, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
A, B = a["per_sentence"], b["per_sentence"]
assert len(A) == len(B), "systems must be scored on the same sentences"


def f05(rows):
    tp = sum(r[0] for r in rows); fp = sum(r[1] for r in rows); fn = sum(r[2] for r in rows)
    p = tp / (tp + fp) if tp + fp else 1.0; r = tp / (tp + fn) if tp + fn else 1.0
    return 100 * 1.25 * p * r / (0.25 * p + r) if p + r else 0.0


rng = random.Random(1); n = len(A); d = []
for _ in range(10000):
    idx = [rng.randrange(n) for _ in range(n)]
    d.append(f05([B[i] for i in idx]) - f05([A[i] for i in idx]))
d.sort()
print(f"F0.5 A={f05(A):.2f} B={f05(B):.2f} delta={f05(B)-f05(A):+.2f}  95% CI [{d[250]:+.2f}, {d[9750]:+.2f}]  "
      f"P(B>A)={sum(x > 0 for x in d)/len(d):.3f}")
