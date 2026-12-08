import argparse, glob, json
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="outputs/v3_large/rows"); ap.add_argument("--out_dir", default="paper/tables")
ap.add_argument("--variants", default="outputs/*/rows/s3.json", help="glob of stage-3 rows of ablation runs (TAG name = folder two levels up)")
a = ap.parse_args()
R = Path(a.rows)


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cells(r):
    if not r:
        return [r"\tbd"] * 4
    return [f"{r['precision']:.1f}", f"{r['recall']:.1f}", f"{r['f05']:.2f}", f"{r['exact_match']:.1f}"]


# values measured in the v2 project (real, from the uploaded logs)
V2 = {"v2_zero": dict(precision=51.52, recall=9.05, f05=26.57, exact_match=10.35),
      "v2_cv": dict(precision=54.90, recall=11.62, f05=31.46, exact_match=12.52)}
blockB = [("v2cv", r"XLM-R\textsubscript{base}, v2: synthetic $\rightarrow$ Gold folds", V2["v2_cv"]),
          ("s1", r"v3 stage 1: synthetic only (zero-shot)", load(R / "s1.json")),
          ("s2", r"\quad + Gold-guided synthetic (stage 2)", load(R / "s2.json")),
          ("s3", r"\quad + fine-tune on Gold folds (stage 3)", load(R / "s3.json")),
          ("ens", r"\quad + 3-seed ensemble", load(R / "ens.json"))]
t = [r"\begin{tabular}{lrrrr}", r"\toprule", r"System & P & R & F$_{0.5}$ & EM \\", r"\midrule",
     r"\multicolumn{5}{l}{\emph{Gold-test split (1,129 sent.), v2 setup}} \\",
     "XLM-R\\textsubscript{base}, synthetic only & " + " & ".join(cells(V2["v2_zero"])) + r" \\", r"\midrule",
     r"\multicolumn{5}{l}{\emph{Pooled 5-fold CV (1,613 sent.)}} \\"]
for _, lab, r in blockB:
    t.append(f"{lab} & " + " & ".join(cells(r)) + r" \\")
t += [r"\bottomrule", r"\end{tabular}"]
Path(a.out_dir).mkdir(parents=True, exist_ok=True)
(Path(a.out_dir) / "main.tex").write_text("\n".join(t) + "\n", encoding="utf-8")

variants = {}
for p in glob.glob(a.variants):
    variants[Path(p).parents[1].name] = load(p)
abl = [("v3_large", r"Full v3 system (stage 3, single model)", load(R / "s3.json")),
       ("v3_base", r"XLM-R\textsubscript{base} instead of large", variants.get("v3_base")),
       ("v3_nofam", r"$-$ auxiliary edit-family head", variants.get("v3_nofam")),
       ("v3_nosfx", r"$-$ morphological suffix labels (plain GECToR labels)", variants.get("v3_nosfx")),
       ("v3_nocompose", r"$-$ multi-error composition (single-error rows only)", variants.get("v3_nocompose")),
       ("v3_nogg", r"$-$ Gold-guided synthetic (stage 2 skipped)", variants.get("v3_nogg")),
       ("v3_keepw05", r"\texttt{\$KEEP} loss weight 0.5", variants.get("v3_keepw05"))]
t = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Variant & P & R & F$_{0.5}$ & EM \\", r"\midrule"]
for _, lab, r in abl:
    t.append(f"{lab} & " + " & ".join(cells(r)) + r" \\")
t += [r"\bottomrule", r"\end{tabular}"]
(Path(a.out_dir) / "ablation.tex").write_text("\n".join(t) + "\n", encoding="utf-8")

ea = load(R / "error_analysis.json")
t = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Category & Gold & P & R & F$_{0.5}$ \\", r"\midrule"]
if ea:
    for k, v in ea.items():
        t.append(f"{k} & {v['gold']} & {v['precision']:.1f} & {v['recall']:.1f} & {v['f05']:.1f} \\\\")
else:
    t.append(r"\multicolumn{5}{c}{\tbd{} (run \texttt{v3/05\_collect.sh})} \\")
t += [r"\bottomrule", r"\end{tabular}"]
(Path(a.out_dir) / "errors.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
print("tables written to", a.out_dir)
