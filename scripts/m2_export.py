import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urdu_gec.align import edit_units
ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--tgt", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
rd = lambda p: Path(p).read_text(encoding="utf-8").split("\n")[:-1]
out = []
for s, t in zip(rd(a.src), rd(a.tgt)):
    sa, ta = s.split(), t.split()
    out.append("S " + s)
    us = edit_units(sa, ta)
    for kind, i1, i2, j1, j2 in us:
        out.append(f"A {i1} {i2}|||UNK|||{' '.join(ta[j1:j2])}|||REQUIRED|||-NONE-|||0")
    if not us:
        out.append("A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0")
    out.append("")
Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote", a.out)
