"""Stanza-guided, morphology-consistent edit reranking on top of GECToR top-K labels.

Every GECToR label at every position is turned into a *span edit* (a, b, new_tokens).
Each candidate gets a score

  s(e) = log p(label) - log p(KEEP)            GECToR evidence (log-odds vs. leaving the word)
       + lam_m * dMorph(e)                     change in signature-LM log-prob in a +-2 window
       + lam_p * V(e)                          paradigm validity of the produced surface form
       - bias[kind(e)]                         per-edit-type over-correction control

An edit is accepted iff s(e) > 0; accepted edits are chosen greedily by score without overlap.
lam_m = lam_p = 0 gives a plain confidence gate (the control row of the ablation).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from .labels import apply_suffix
from .morph import BOS, EOS, UNK, make_sig, record_sigs

KINDS = ("S", "D", "I", "M", "P")


@dataclass
class Weights:
    lam_m: float = 1.0
    lam_p: float = 0.5
    bias: dict = field(default_factory=lambda: {k: 0.0 for k in KINDS})
    min_prob: float = 0.01

    def to_json(self):
        return dict(lam_m=self.lam_m, lam_p=self.lam_p, bias=self.bias, min_prob=self.min_prob)

    @classmethod
    def from_json(cls, d):
        w = cls(); w.lam_m = d["lam_m"]; w.lam_p = d["lam_p"]; w.bias = {**w.bias, **d["bias"]}; w.min_prob = d.get("min_prob", .01)
        return w


@dataclass
class Edit:
    pos: int; label: str; prob: float; keep: float
    a: int; b: int; new: list; kind: str; rule: str | None = None
    score: float = 0.0

    @property
    def key(self):                       # same convention as scripts/score.py
        return (self.a, self.b, " ".join(self.new))


def label_to_edit(src, pos, label, prob, keep):
    """pos: index into [$START]+src. Returns Edit or None."""
    i = pos - 1
    if label.startswith("$APPEND_"):
        return Edit(pos, label, prob, keep, pos, pos, [label[8:]], "I")
    if pos == 0 or i >= len(src):
        return None
    tok = src[i]
    if label == "$DELETE":
        return Edit(pos, label, prob, keep, i, i + 1, [], "D")
    if label.startswith("$REPLACE_"):
        w = label[9:]
        return Edit(pos, label, prob, keep, i, i + 1, [w], "S") if w != tok else None
    if label.startswith("$TRANSFORM_SFX_"):
        rule = label[len("$TRANSFORM_SFX_"):]
        w = apply_suffix(tok, rule)
        return Edit(pos, label, prob, keep, i, i + 1, [w], "S", rule) if w and w != tok else None
    if label == "$MERGE_SPACE":
        return Edit(pos, label, prob, keep, i, i + 2, [tok + src[i + 1]], "M") if i + 1 < len(src) else None
    if label.startswith("$SPLIT_"):
        k = int(label[7:])
        return Edit(pos, label, prob, keep, i, i + 1, [tok[:k], tok[k:]], "P") if 0 < k < len(tok) else None
    return None


def candidates(src, pos_topk, min_prob):
    """pos_topk: list over positions 0..n of (keep_prob, [(label, prob), ...])."""
    out = []
    for pos, (keep, tops) in enumerate(pos_topk):
        for label, p in tops:
            if p < min_prob:
                continue
            e = label_to_edit(src, pos, label, p, max(keep, 1e-9))
            if e:
                out.append(e)
    return out


def _window(sigs, a, b):
    left = sigs[max(0, a - 2):a]
    left = [BOS] * (2 - len(left)) + left
    right = sigs[b:b + 2]
    if len(right) < 2:
        right = right + [EOS]
    return left, right


def morph_gain(bank, sigs, upos, e, new_sigs):
    left, right = _window(sigs, e.a, e.b)
    old = bank.lm.score(left + sigs[e.a:e.b] + right)
    new = bank.lm.score(left + new_sigs + right)
    return new - old


def new_signatures(bank, sigs, upos, e):
    if e.kind == "S":
        s, _ = bank.predict_sig(sigs[e.a], upos[e.a], e.rule, e.new[0])
        return [s]
    if e.kind == "D":
        return []
    return [bank.lex_sig(w) or UNK for w in e.new]


def validity(bank, lemmas, e, src):
    if e.kind == "D":
        return 0.0
    if e.kind == "S":
        w = e.new[0]
        if bank.lemma_of(w) is None:
            return -1.0
        return 1.0 if bank.lemma_of(w) == lemmas[e.a] else 0.0
    if e.kind == "I":
        return 0.0 if bank.lemma_of(e.new[0]) is not None else -1.0
    if e.kind == "M":
        return 1.0 if bank.lemma_of(e.new[0]) is not None else -1.0
    return 1.0 if all(bank.lemma_of(w) is not None for w in e.new) else -1.0   # split


def neutral_record(src):
    return dict(t=src, l=list(src), u=["X"] * len(src), f=[""] * len(src))


def score_edits(src, cands, rec, bank, W):
    rec = rec if rec and len(rec["t"]) == len(src) else neutral_record(src)
    sigs, upos, lemmas = record_sigs(rec), rec["u"], rec["l"]
    for e in cands:
        s = math.log(max(e.prob, 1e-9)) - math.log(e.keep)
        if W.lam_m and bank is not None:
            s += W.lam_m * morph_gain(bank, sigs, upos, e, new_signatures(bank, sigs, upos, e))
        if W.lam_p and bank is not None:
            s += W.lam_p * validity(bank, lemmas, e, src)
        e.score = s - W.bias.get(e.kind, 0.0)
    return cands


def _overlap(x, y):
    if x.a == x.b and y.a == y.b:
        return x.a == y.a
    if x.a == x.b:
        return y.a < x.a < y.b
    if y.a == y.b:
        return x.a < y.a < x.b
    return x.a < y.b and y.a < x.b


def select(cands):
    acc = []
    for e in sorted(cands, key=lambda e: -e.score):
        if e.score <= 0:
            break
        if all(not _overlap(e, o) for o in acc):
            acc.append(e)
    return acc


def apply_edits(src, edits):
    by_start = {}
    for e in sorted(edits, key=lambda e: (e.a, e.b != e.a)):   # insertions before replacements at the same slot
        by_start.setdefault(e.a, []).append(e)
    out, i = [], 0
    while i <= len(src):
        skip_to = i
        for e in by_start.get(i, []):
            out.extend(e.new)
            if e.b > i:
                skip_to = max(skip_to, e.b)
        if i == len(src):
            break
        if skip_to > i:
            i = skip_to
        else:
            out.append(src[i]); i += 1
    return out


def rerank_sentence(src, pos_topk, rec, bank, W):
    cands = score_edits(src, candidates(src, pos_topk, W.min_prob), rec, bank, W)
    acc = select(cands)
    return apply_edits(src, acc), acc, cands
