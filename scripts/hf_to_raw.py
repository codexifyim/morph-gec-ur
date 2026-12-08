import argparse, csv, hashlib, json, random, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.normalize import normalize, tokenize
from urdu_gec.align import edit_units

COLS = ("incorrect_sentence", "correct_sentence", "errant_style_edit_tags")


def load_rows(spec):
    p = Path(spec)
    if p.is_dir():                                   # offline folder: parquet/csv/jsonl shards or datasets.save_to_disk
        files = sorted(f for ext in ("parquet", "csv", "jsonl") for f in p.rglob(f"*.{ext}"))
        if files:
            rows = []
            for f in files:
                rows += load_rows(str(f))
            return rows
        from datasets import load_from_disk
        ds = load_from_disk(str(p))
        ds = ds["train"] if hasattr(ds, "keys") else ds
        return [dict(r) for r in ds]
    if p.exists():
        if p.suffix == ".csv":
            return list(csv.DictReader(open(p, encoding="utf-8")))
        if p.suffix in (".jsonl", ".json"):
            return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if p.suffix == ".parquet":
            import pandas as pd
            return pd.read_parquet(p).to_dict("records")
        raise ValueError(f"unsupported file {p}")
    from datasets import load_dataset          # HF id
    ds = load_dataset(spec, split="train")
    return [dict(r) for r in ds]


def h(s, seed):  # deterministic uniform [0,1)
    return int(hashlib.md5(f"{seed}|{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def prep(row, norm):
    s = tokenize(normalize(row[COLS[0]], **norm)); t = tokenize(normalize(row[COLS[1]], **norm))
    return s, t, (row.get(COLS[2]) or "").strip()


def write(path, lines):
    Path(path).write_text("".join(l + "\n" for l in lines), encoding="utf-8")


def n_edits(s, t):
    return len(edit_units(s, t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="Kagura-Ahad-123/UrduGEC-Synthetic")
    ap.add_argument("--gold", default="Kagura-Ahad-123/UrduGEC-Gold")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--synth_dev_frac", type=float, default=0.003, help="fraction of clean-sentence GROUPS held out")
    ap.add_argument("--max_synth", type=int, default=600000, help="cap on training pairs (RAM: GECToR dataset stores 3 lists/sentence)")
    ap.add_argument("--max_tokens", type=int, default=120)
    ap.add_argument("--tag_keep", default="U:NOUN=0.15,U:PROPN=0.15,U:ADJ=0.15,U:VERB=0.15,U:NUM=0.3,U:ADV=0.3",
                    help="keep-probability per exact tag (random content-word insertions are unrealistic)")
    ap.add_argument("--gold_dev_frac", type=float, default=0.3)
    ap.add_argument("--gold_folds", type=int, default=5)
    ap.add_argument("--no_strip_diacritics", action="store_true")
    a = ap.parse_args()
    norm = dict(strip_diacritics=not a.no_strip_diacritics)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    keep_p = {k: float(v) for k, v in (x.split("=") for x in a.tag_keep.split(",") if x)}
    rep = {"norm": norm}

    # ---------------- Synthetic ----------------
    rows = load_rows(a.synth)
    st, tags_all, tags_kept = Counter(), Counter(), Counter()
    seen, tr, dv = set(), [], []
    for r in rows:
        s, t, tag = prep(r, norm)
        st["rows"] += 1; tags_all[tag] += 1
        if not s or not t or len(s) > a.max_tokens or len(t) > a.max_tokens:
            st["drop_empty_or_long"] += 1; continue
        if s == t:
            st["drop_identical_after_norm(spacing-only)"] += 1; continue
        key = (" ".join(s), " ".join(t))
        if key in seen:
            st["drop_duplicate"] += 1; continue
        seen.add(key)
        group = " ".join(t)
        if h(group, a.seed) < a.synth_dev_frac:
            dv.append((s, t)); continue
        if rng.random() > keep_p.get(tag, 1.0):
            st["drop_tag_downsample"] += 1; continue
        tags_kept[tag] += 1
        tr.append((s, t))
    rng.shuffle(tr)
    if len(tr) > a.max_synth:
        st["drop_max_synth"] += len(tr) - a.max_synth; tr = tr[: a.max_synth]
    write(out / "synth.train.src.txt", [" ".join(s) for s, _ in tr]); write(out / "synth.train.tgt.txt", [" ".join(t) for _, t in tr])
    write(out / "synth.dev.src.txt", [" ".join(s) for s, _ in dv]); write(out / "synth.dev.tgt.txt", [" ".join(t) for _, t in dv])
    rep["synthetic"] = dict(stats=dict(st), train=len(tr), dev_groups_rows=len(dv),
                            tags_before=dict(tags_all.most_common()), tags_kept=dict(tags_kept.most_common()))

    # ---------------- Gold ----------------
    g = load_rows(a.gold)
    pairs, gs = [], Counter()
    for r in g:
        s, t, tag = prep(r, norm)
        gs["rows"] += 1
        if not s or not t:
            gs["drop_empty"] += 1; continue
        if s == t:
            gs["identical_after_norm (edit erased by normalisation!)"] += 1
        pairs.append((s, t, tag))
    pairs.sort(key=lambda p: h(" ".join(p[1]), a.seed))     # deterministic shuffle by sentence
    ndev = int(round(a.gold_dev_frac * len(pairs)))
    dev, test = pairs[:ndev], pairs[ndev:]
    for name, part in (("dev", dev), ("test", test)):
        write(out / f"gold.{name}.src.txt", [" ".join(s) for s, _, _ in part])
        write(out / f"gold.{name}.tgt.txt", [" ".join(t) for _, t, _ in part])
    for k in range(a.gold_folds):
        part = [p for i, p in enumerate(pairs) if i % a.gold_folds == k]
        write(out / f"gold.fold{k}.src.txt", [" ".join(s) for s, _, _ in part])
        write(out / f"gold.fold{k}.tgt.txt", [" ".join(t) for _, t, _ in part])
    hist = Counter(min(n_edits(s, t), 8) for s, t, _ in dev)
    n = sum(hist.values()) or 1
    rep["gold"] = dict(stats=dict(gs), dev=len(dev), test=len(test), folds=a.gold_folds,
                       dev_edit_hist={str(k): v for k, v in sorted(hist.items())},
                       dev_edit_probs={str(k): round(v / n, 4) for k, v in sorted(hist.items())},
                       mean_edits_dev=round(sum(k * v for k, v in hist.items()) / n, 2),
                       tag_counts=dict(Counter(x for _, _, tg in pairs for x in tg.split()).most_common()))
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"synthetic_train": len(tr), "gold_dev": len(dev), "gold_test": len(test),
                      "mean_edits_gold_dev": rep["gold"]["mean_edits_dev"], "synth_stats": dict(st), "gold_stats": dict(gs)},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
