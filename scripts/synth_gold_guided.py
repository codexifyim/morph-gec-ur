import argparse, json, random, sys
from pathlib import Path


def temper(d, tau):
    ks = list(d)
    return ks, [d[k] ** tau for k in ks]


class Gen:
    def __init__(self, conf, tau=0.5, sfx_mass=0.3, miss_mass=1.0, extra_mass=0.6, min_len=4):
        self.c, self.tau, self.min_len = conf, tau, min_len
        self.sub_w = {w: sum(v.values()) ** tau for w, v in conf["sub"].items()}
        self.sfx_items = [(new, old, n ** tau) for new, d in conf["sfx"].items() for old, n in d.items()]
        self.sfx_by_new = {}
        for new, old, w in self.sfx_items:
            if new:
                self.sfx_by_new.setdefault(new, []).append((old, w))
        self.miss = {w: n ** tau for w, n in conf["missing"].items()}
        self.extra_w = {p: sum(v.values()) ** tau for p, v in conf["extra"].items()}
        self.sfx_mass, self.miss_mass, self.extra_mass = sfx_mass, miss_mass, extra_mass
        kh = conf["k_hist"]
        self.ks = [max(1, int(k)) for k in kh]
        self.kp = [kh[k] for k in kh]

    def candidates(self, toks):
        cands = []  # (weight, kind, idx, payload)
        for i, w in enumerate(toks):
            if w in self.sub_w:
                cands.append((self.sub_w[w], "SUB", i, w))
            elif len(w) >= 3:
                for new, opts in self.sfx_by_new.items():
                    if w.endswith(new) and len(w) > len(new):
                        tw = sum(x for _, x in opts)
                        cands.append((self.sfx_mass * tw ** 0.5, "SFX", i, (new, opts)))
                        break
            if w in self.miss and len(toks) >= self.min_len:
                cands.append((self.miss_mass * self.miss[w], "MISS", i, w))
            if w in self.extra_w:
                cands.append((self.extra_mass * self.extra_w[w], "EXTRA", i, w))
        if toks and "<s>" in self.extra_w:
            cands.append((self.extra_mass * self.extra_w["<s>"], "EXTRA", -1, "<s>"))
        return cands

    def corrupt(self, toks, rng):
        cands = self.candidates(toks)
        if not cands:
            return None
        k = rng.choices(self.ks, self.kp)[0]
        out, used, chosen = list(toks), set(), []
        pool = cands[:]
        while pool and len(chosen) < k:
            c = rng.choices(pool, [x[0] for x in pool])[0]
            pool.remove(c)
            if c[2] in used:
                continue
            used.add(c[2]); chosen.append(c)
        edits = {}  # idx -> replacement list (SUB/SFX/MISS) ; ins_after[idx] -> word
        ins_after = {}
        for _, kind, i, p in chosen:
            if kind == "SUB":
                ks, ws = temper(self.c["sub"][p], self.tau)
                edits[i] = [rng.choices(ks, ws)[0]]
            elif kind == "SFX":
                new, opts = p
                old = rng.choices([o for o, _ in opts], [x for _, x in opts])[0]
                edits[i] = [toks[i][: len(toks[i]) - len(new)] + old]
            elif kind == "MISS":
                edits[i] = []
            else:
                ks, ws = temper(self.c["extra"][p], self.tau)
                ins_after[i] = rng.choices(ks, ws)[0]
        res = []
        if -1 in ins_after:
            res.append(ins_after[-1])
        for i, w in enumerate(toks):
            res.extend(edits[i] if i in edits else [w])
            if i in ins_after:
                res.append(ins_after[i])
        return res if res != toks and res else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True, help="one tokenised CLEAN sentence per line")
    ap.add_argument("--conf", required=True); ap.add_argument("--out_src", required=True); ap.add_argument("--out_tgt", required=True)
    ap.add_argument("--n", type=int, default=200000, help="number of erroneous pairs")
    ap.add_argument("--clean_frac", type=float, default=0.10)
    ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--sfx_mass", type=float, default=0.3)
    ap.add_argument("--max_tokens", type=int, default=80); ap.add_argument("--seed", type=int, default=10)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    conf = json.loads(Path(a.conf).read_text(encoding="utf-8"))
    g = Gen(conf, a.tau, a.sfx_mass)
    clean = [l for l in Path(a.clean).read_text(encoding="utf-8").split("\n") if l and len(l.split()) <= a.max_tokens]
    rng.shuffle(clean)
    S, T, kinds, tries = [], [], 0, 0
    i = 0
    while len(S) < a.n and tries < a.n * 6:
        t = clean[i % len(clean)].split(); i += 1; tries += 1
        s = g.corrupt(t, rng)
        if s:
            S.append(" ".join(s)); T.append(" ".join(t))
    nc = int(len(S) * a.clean_frac / (1 - a.clean_frac))
    for j in range(nc):
        t = clean[(i + j) % len(clean)]; S.append(t); T.append(t)
    idx = list(range(len(S))); rng.shuffle(idx)
    Path(a.out_src).write_text("\n".join(S[j] for j in idx) + "\n", encoding="utf-8")
    Path(a.out_tgt).write_text("\n".join(T[j] for j in idx) + "\n", encoding="utf-8")
    print(f"wrote {len(S)} pairs ({len(S) - nc} erroneous, {nc} clean) from {len(clean)} clean sentences")
