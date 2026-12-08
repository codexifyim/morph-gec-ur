"""Cost-aware token aligner shared by the label encoder AND the scorer.

difflib.SequenceMatcher (used in the original kit) is a heuristic (longest
matching block) and mis-aligns repeated Urdu function words (کی، ہے، کے ...).
Here we use a Levenshtein DP whose substitution cost depends on character
similarity, so کرتا->کرتی is always a substitution, never delete+insert.
"""
from __future__ import annotations
from functools import lru_cache

try:  # fast path
    import Levenshtein as _L
    def _lev(a: str, b: str) -> int:
        return _L.distance(a, b)
except Exception:  # pragma: no cover
    def _lev(a: str, b: str) -> int:
        if a == b:
            return 0
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


@lru_cache(maxsize=200_000)
def sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return 0.4 + 0.6 * _lev(a, b) / max(len(a), len(b), 1)


def align_ops(src: list[str], tgt: list[str]):
    """Return ops [(op, i, j)], op in M,S,D,I. i/j index src/tgt at that op
    (for D only i is meaningful, for I only j; i = #src tokens consumed)."""
    n, m = len(src), len(tgt)
    p = 0
    while p < n and p < m and src[p] == tgt[p]:
        p += 1
    q = 0
    while q < n - p and q < m - p and src[n - 1 - q] == tgt[m - 1 - q]:
        q += 1
    a, b = src[p:n - q], tgt[p:m - q]
    ops = [("M", i, i) for i in range(p)]
    if a or b:
        na, nb = len(a), len(b)
        D = [[0.0] * (nb + 1) for _ in range(na + 1)]
        for i in range(1, na + 1):
            D[i][0] = float(i)
        for j in range(1, nb + 1):
            D[0][j] = float(j)
        for i in range(1, na + 1):
            for j in range(1, nb + 1):
                D[i][j] = min(D[i - 1][j - 1] + sub_cost(a[i - 1], b[j - 1]),
                              D[i - 1][j] + 1.0, D[i][j - 1] + 1.0)
        i, j, mid = na, nb, []
        while i > 0 or j > 0:
            if i > 0 and j > 0 and abs(D[i][j] - (D[i - 1][j - 1] + sub_cost(a[i - 1], b[j - 1]))) < 1e-9:
                mid.append(("M" if a[i - 1] == b[j - 1] else "S", p + i - 1, p + j - 1)); i -= 1; j -= 1
            elif i > 0 and abs(D[i][j] - (D[i - 1][j] + 1.0)) < 1e-9:
                mid.append(("D", p + i - 1, p + j)); i -= 1
            else:
                mid.append(("I", p + i, p + j - 1)); j -= 1
        ops += mid[::-1]
    for k in range(q):
        ops.append(("M", n - q + k, m - q + k))
    return ops


def edit_units(src: list[str], tgt: list[str]):
    """Group alignment into edit units.

    kinds: S (1->1 replace), D (delete), I (insert before src[i1]),
    MERGE (k src tokens -> 1 tgt token, same characters), SPLIT (1->k),
    BLOCK (k->m, same characters, both >1).
    Each unit: (kind, i1, i2, j1, j2).
    """
    ops = align_ops(src, tgt)
    units, chunk = [], []

    def flush():
        if not chunk:
            return
        i1 = min((o[1] for o in chunk if o[0] in "SD"), default=None)
        # robust span computation from the ops themselves
        si = [o[1] for o in chunk if o[0] in "SD"]
        tj = [o[2] for o in chunk if o[0] in "SI"]
        first = chunk[0]
        ai1 = si[0] if si else first[1]
        ai2 = si[-1] + 1 if si else first[1]
        bj1 = tj[0] if tj else first[2]
        bj2 = tj[-1] + 1 if tj else first[2]
        # D ops carry j = tgt position; use it for empty-target spans
        if not tj:
            bj1 = bj2 = chunk[0][2]
        if not si:
            ai1 = ai2 = chunk[0][1]
        s_seg, t_seg = src[ai1:ai2], tgt[bj1:bj2]
        if s_seg and t_seg and (len(s_seg) > 1 or len(t_seg) > 1) and "".join(s_seg) == "".join(t_seg):
            cs, ct, a, b = 0, 0, ai1, bj1
            si_, tj_ = 0, 0
            while si_ < len(s_seg) or tj_ < len(t_seg):
                ls, lt = 0, 0
                s_start, t_start = si_, tj_
                ls += len(s_seg[si_]); si_ += 1
                lt += len(t_seg[tj_]); tj_ += 1
                while ls != lt:
                    if ls < lt:
                        ls += len(s_seg[si_]); si_ += 1
                    else:
                        lt += len(t_seg[tj_]); tj_ += 1
                a1, a2, b1, b2 = ai1 + s_start, ai1 + si_, bj1 + t_start, bj1 + tj_
                na, nb = a2 - a1, b2 - b1
                if na == 1 and nb == 1:
                    if src[a1] != tgt[b1]:
                        units.append(("S", a1, a2, b1, b2))
                elif nb == 1:
                    units.append(("MERGE", a1, a2, b1, b2))
                elif na == 1:
                    units.append(("SPLIT", a1, a2, b1, b2))
                else:
                    units.append(("BLOCK", a1, a2, b1, b2))
        else:
            for kind, i, j in chunk:
                if kind == "S":
                    units.append(("S", i, i + 1, j, j + 1))
                elif kind == "D":
                    units.append(("D", i, i + 1, j, j))
                else:
                    units.append(("I", i, i, j, j + 1))
        chunk.clear()

    for op in ops:
        if op[0] == "M":
            flush()
        else:
            chunk.append(op)
    flush()
    return units
