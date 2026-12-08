from __future__ import annotations
import gzip, json, math
from collections import Counter, defaultdict

SIG_KEYS = ("Gender", "Number", "Case", "Person", "VerbForm", "Aspect")
_K3 = {k: k[:3] for k in SIG_KEYS}
_FROM3 = {v: k for k, v in _K3.items()}
BOS, EOS, UNK = "<s>", "</s>", "<unk>"
SEP = "\t"


def parse_feats(s):
    if not s or s == "_":
        return {}
    return dict(x.split("=", 1) for x in s.split("|") if "=" in x)


def make_sig(upos, feats, keys=SIG_KEYS):
    f = parse_feats(feats) if isinstance(feats, str) or feats is None else feats
    return "|".join([upos or "X"] + [f"{_K3[k]}={f[k]}" for k in keys if k in f])


def sig_fields(sig):
    parts = sig.split("|")
    return parts[0], dict(p.split("=", 1) for p in parts[1:] if "=" in p)


def _build(upos, fields):
    order = [_K3[k] for k in SIG_KEYS]
    return "|".join([upos] + [f"{k}={fields[k]}" for k in order if k in fields])


def sig_delta(s_src, s_tgt):
    """'' if identical, else e.g. 'UPOS:VERB>AUX;Gen:Masc>Fem'."""
    if s_src == s_tgt:
        return ""
    u1, f1 = sig_fields(s_src); u2, f2 = sig_fields(s_tgt)
    d = [] if u1 == u2 else [f"UPOS:{u1}>{u2}"]
    for k in sorted(set(f1) | set(f2)):
        if f1.get(k) != f2.get(k):
            d.append(f"{k}:{f1.get(k, '-')}>{f2.get(k, '-')}")
    return ";".join(d)


def apply_delta(sig, delta):
    """Apply a feature delta to a signature; None if the delta does not fit."""
    u, f = sig_fields(sig)
    f = dict(f)
    for part in filter(None, delta.split(";")):
        k, rest = part.split(":", 1)
        old, new = rest.split(">", 1)
        if k == "UPOS":
            if u != old:
                return None
            u = new
        else:
            if f.get(k, "-") != old:
                return None
            if new == "-":
                f.pop(k, None)
            else:
                f[k] = new
    return _build(u, f)


class SigLM:
    """Linear-interpolated trigram LM over signatures (lambdas fixed; documented in the paper)."""
    L3, L2, L1 = 0.6, 0.3, 0.1

    def __init__(self):
        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        self.ctx1, self.ctx2 = Counter(), Counter()
        self.N = 0

    def add(self, sigs):
        seq = [BOS, BOS] + list(sigs) + [EOS]
        for k in range(2, len(seq)):
            a, b, c = seq[k - 2], seq[k - 1], seq[k]
            self.tri[a + SEP + b + SEP + c] += 1; self.ctx2[a + SEP + b] += 1
            self.bi[b + SEP + c] += 1; self.ctx1[b] += 1
            self.uni[c] += 1; self.N += 1

    def logp(self, a, b, c):
        t = self.tri.get(a + SEP + b + SEP + c, 0); t2 = self.ctx2.get(a + SEP + b, 0)
        bb = self.bi.get(b + SEP + c, 0); b1 = self.ctx1.get(b, 0)
        p1 = (self.uni.get(c, 0) + 0.1) / (self.N + 0.1 * (len(self.uni) + 1))
        p2 = bb / b1 if b1 else p1
        p3 = t / t2 if t2 else p2
        p = self.L3 * p3 + self.L2 * p2 + self.L1 * p1
        return math.log(p)

    def score(self, seq):
        """Sum log p(seq[k] | seq[k-2], seq[k-1]) for k >= 2."""
        return sum(self.logp(seq[k - 2], seq[k - 1], seq[k]) for k in range(2, len(seq)))


class MorphBank:
    def __init__(self):
        self.lex = {}            # surface -> [lemma, sig, count]
        self.trans = {}          # key -> {delta: count}
        self.lm = SigLM()

    # ---------- lookups ----------
    def lex_sig(self, w):
        e = self.lex.get(w)
        return e[1] if e else None

    def lemma_of(self, w):
        e = self.lex.get(w)
        return e[0] if e else None

    def predict_sig(self, old_sig, old_upos, rule, new_surface):
        """Signature of a candidate form: lexicon first, else transition-bank delta, else UNK."""
        s = self.lex_sig(new_surface)
        if s is not None:
            return s, "lex"
        if rule and old_sig:
            for key in (f"{rule}{SEP}{old_upos}", f"{rule}{SEP}*"):
                c = self.trans.get(key)
                if c:
                    d = max(c.items(), key=lambda x: x[1])[0]
                    s = apply_delta(old_sig, d)
                    if s:
                        return s, "delta"
        return UNK, "unk"

    # ---------- IO ----------
    def save(self, path):
        obj = dict(lex=self.lex, trans=self.trans,
                   lm=dict(uni=self.lm.uni, bi=self.lm.bi, tri=self.lm.tri, ctx1=self.lm.ctx1,
                           ctx2=self.lm.ctx2, N=self.lm.N))
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            o = json.load(f)
        b = cls(); b.lex = o["lex"]; b.trans = o["trans"]
        m = o["lm"]
        b.lm.uni, b.lm.bi, b.lm.tri = Counter(m["uni"]), Counter(m["bi"]), Counter(m["tri"])
        b.lm.ctx1, b.lm.ctx2, b.lm.N = Counter(m["ctx1"]), Counter(m["ctx2"]), m["N"]
        return b


def record_sigs(rec):
    return [make_sig(u, f) for u, f in zip(rec["u"], rec["f"])]


def build_bank(tgt_records, pair_records, suffix_rule, edit_units, min_lex_count=1):
    """tgt_records: iterable of annotation dicts for CLEAN sentences.
    pair_records: iterable of (src_rec, tgt_rec) for the same sentence pair."""
    bank = MorphBank()
    lexc = defaultdict(Counter)
    for r in tgt_records:
        sigs = record_sigs(r)
        for t, l, s in zip(r["t"], r["l"], sigs):
            lexc[t][(l, s)] += 1
        bank.lm.add(sigs)
    for w, c in lexc.items():
        n = sum(c.values())
        if n < min_lex_count:
            continue
        (lemma, sig), _ = c.most_common(1)[0]
        bank.lex[w] = [lemma, sig, n]
    trans = defaultdict(Counter)
    for rs, rt in pair_records:
        ss, st = record_sigs(rs), record_sigs(rt)
        for kind, i1, i2, j1, j2 in edit_units(rs["t"], rt["t"]):
            if kind != "S":
                continue
            r = suffix_rule(rs["t"][i1], rt["t"][j1])
            if not r:
                continue
            key, d = f"{r[0]}>{r[1]}", sig_delta(ss[i1], st[j1])
            for up in (rs["u"][i1], "*"):
                trans[f"{key}{SEP}{up}"][d] += 1
    bank.trans = {k: dict(v) for k, v in trans.items()}
    return bank
