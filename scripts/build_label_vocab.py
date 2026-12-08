import argparse, json
from collections import Counter
from pathlib import Path
OOV, KEEP, PAD = "<OOV>", "$KEEP", "<PAD>"

def labels(path):
    for line in open(path, encoding="utf-8"):
        for it in line.split():
            if "SEPL|||SEPR" in it:
                yield it.split("SEPL|||SEPR", 1)[1].split("SEPL__SEPR", 1)[0]

ap = argparse.ArgumentParser()
ap.add_argument("--tagged", nargs="+", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--n_max_labels", type=int, default=8000); ap.add_argument("--min_freq", type=int, default=2)
ap.add_argument("--model_id", default="xlm-roberta-large")
ap.add_argument("--min_freq_append", type=int, default=2, help="floor for lexical $APPEND_* (content words); punctuation/function words use --min_freq")
ap.add_argument("--min_freq_replace", type=int, default=2, help="floor for lexical $REPLACE_* content words")
ap.add_argument("--dev_tagged", default=None, help="only for the coverage report")
a = ap.parse_args()
c = Counter(l for f in a.tagged for l in labels(f))
for k in (OOV, KEEP, PAD): c.pop(k, None)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gector.families import label_family


def floor(l):
    f = label_family(l)
    if f == "APPEND_OTHER":
        return max(a.min_freq, a.min_freq_append)
    if f == "REPLACE_OTHER":
        return max(a.min_freq, a.min_freq_replace)
    return a.min_freq


sel = [l for l, n in sorted(c.items(), key=lambda x: (-x[1], x[0])) if n >= floor(l)][: a.n_max_labels - 2]
l2i = {OOV: 0, KEEP: 1}
for l in sel: l2i[l] = len(l2i)
l2i[PAD] = len(l2i)
cfg = dict(model_type="gector", model_id=a.model_id, p_dropout=0.0, label_pad_token=PAD, label_oov_token=OOV,
           d_pad_token=PAD, keep_label=KEEP, correct_label="$CORRECT", incorrect_label="$INCORRECT",
           label_smoothing=0.0, has_add_pooling_layer=True, initializer_range=0.02, is_official_model=False,
           label2id=l2i, id2label={str(v): k for k, v in l2i.items()}, d_label2id={"$CORRECT": 0, "$INCORRECT": 1, PAD: 2})
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
rep = {"vocab_size": len(l2i), "unique_labels_before_cut": len(c)}
fam = Counter(l.split("_")[0] + ("_SFX" if l.startswith("$TRANSFORM_SFX") else "") for l in sel)
rep["selected_by_family"] = dict(fam)
rep["selected_by_edit_family"] = dict(Counter(label_family(l) for l in sel))
if a.dev_tagged:
    d = Counter(labels(a.dev_tagged)); tot = sum(d.values()); non = {k: v for k, v in d.items() if k != KEEP}
    nt = sum(non.values()); unk = sum(v for k, v in non.items() if k not in l2i)
    rep["dev_nonkeep_label_coverage_pct"] = 100 * (1 - unk / max(nt, 1))
(out / "vocab_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(rep)
