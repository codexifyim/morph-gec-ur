"""Urdu-aware GECToR label encoder / decoder (no Stanza needed).

Labels per source token (first op is what the trainer uses; later ops are
kept in the file for completeness and fixed by iterative inference):
  $KEEP  $DELETE  $APPEND_w  $REPLACE_w
  $TRANSFORM_SFX_<old>><new>   suffix rewrite  (کرتا -> کرتی : "تا>تی")
  $MERGE_SPACE                  glue token to next one (کر نا -> کرنا)
  $SPLIT_<k>                    split token after k characters (ہےکل -> ہے کل)

Suffix transforms are the *morphological* mechanism: they generalise over
every verb/noun/adjective/auxiliary that shares the inflection, so one label
covers thousands of surface pairs and no POS tagger is required.
"""
from __future__ import annotations
from collections import Counter
from .align import edit_units

START = "$START"
PRIORITY = ("$TRANSFORM", "$REPLACE", "$DELETE", "$MERGE", "$SPLIT", "$APPEND")


def common_prefix_len(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def suffix_rule(s: str, t: str, max_suffix: int = 5):
    """Return (old,new) suffix rule turning s into t, or None."""
    k = common_prefix_len(s, t)
    if k == 0:                       # need a non-empty shared stem
        return None
    old, new = s[k:], t[k:]
    if len(old) > max_suffix or len(new) > max_suffix or (not old and not new):
        return None
    return old, new


def apply_suffix(token: str, rule: str):
    old, new = rule.split(">", 1)
    if old and not token.endswith(old):
        return None
    stem = token[: len(token) - len(old)] if old else token
    return stem + new if stem else None


def _prio(label: str) -> int:
    for i, p in enumerate(PRIORITY):
        if label.startswith(p):
            return i
    return len(PRIORITY)


def encode_sentence(src: list[str], tgt: list[str], sfx_ok=None):
    """-> list of op-lists, len(src)+1 (index 0 is $START)."""
    ops = [[] for _ in range(len(src) + 1)]
    stats = Counter()
    for kind, i1, i2, j1, j2 in edit_units(src, tgt):
        if kind == "D":
            ops[i1 + 1].append("$DELETE"); stats["delete"] += 1
        elif kind == "I":
            ops[i1].append(f"$APPEND_{tgt[j1]}"); stats["append"] += 1   # i1==0 -> $START
        elif kind == "S":
            r = suffix_rule(src[i1], tgt[j1])
            if r and (sfx_ok is None or r in sfx_ok):
                ops[i1 + 1].append(f"$TRANSFORM_SFX_{r[0]}>{r[1]}"); stats["suffix"] += 1
            else:
                ops[i1 + 1].append(f"$REPLACE_{tgt[j1]}"); stats["replace"] += 1
        elif kind == "MERGE":
            for i in range(i1, i2 - 1):
                ops[i + 1].append("$MERGE_SPACE")
            stats["merge"] += 1
        elif kind == "SPLIT":
            pieces = tgt[j1:j2]
            ops[i1 + 1].append(f"$SPLIT_{len(pieces[0])}")
            for extra in pieces[2:]:   # 3+ pieces: rest handled by next iteration
                stats["split_extra"] += 1
            stats["split"] += 1
        else:  # BLOCK k->m with identical characters: replace head, delete rest
            ops[i1 + 1].append(f"$REPLACE_{tgt[j1]}")
            for i in range(i1 + 1, i2):
                ops[i + 1].append("$DELETE")
            for j in range(j1 + 1, j2):
                ops[i1 + 1].append(f"$APPEND_{tgt[j]}")
            stats["block"] += 1
    for o in ops:
        o.sort(key=_prio)
    return ops, stats


def apply_labels(tokens: list[str], labels: list[str]) -> list[str]:
    """Apply ONE label per token (inference semantics; mirrors predict.py)."""
    out = []
    skip_merge = False
    for tok, lab in zip(tokens, labels):
        if tok == START:
            continue
        new = [tok]
        if lab.startswith("$REPLACE_"):
            new = [lab[len("$REPLACE_"):]]
        elif lab.startswith("$TRANSFORM_SFX_"):
            r = apply_suffix(tok, lab[len("$TRANSFORM_SFX_"):])
            new = [r if r else tok]
        elif lab == "$DELETE":
            new = []
        elif lab.startswith("$SPLIT_"):
            k = int(lab[len("$SPLIT_"):])
            new = [tok[:k], tok[k:]] if 0 < k < len(tok) else [tok]
        elif lab.startswith("$APPEND_"):
            new = [tok, lab[len("$APPEND_"):]]
        out.append(("MERGE" if lab == "$MERGE_SPACE" else None, new))
    res, glue = [], False
    for flag, new in out:
        if glue and res and new:
            res[-1] += new[0]; res.extend(new[1:])
        else:
            res.extend(new)
        glue = flag == "MERGE"
    return res


def apply_full(src: list[str], ops: list[list[str]]) -> list[str]:
    """Apply ALL ops (used only to verify the encoder is lossless)."""
    toks = [START] + src
    res, glue = [], False
    for tok, o in zip(toks, ops):
        pieces, deleted, merge = [tok], False, False
        for lab in o:
            if lab.startswith("$REPLACE_"):
                pieces[0] = lab[len("$REPLACE_"):]
            elif lab.startswith("$TRANSFORM_SFX_"):
                r = apply_suffix(pieces[0], lab[len("$TRANSFORM_SFX_"):])
                if r: pieces[0] = r
            elif lab == "$DELETE":
                deleted = True
            elif lab == "$MERGE_SPACE":
                merge = True
            elif lab.startswith("$SPLIT_"):
                k = int(lab[len("$SPLIT_"):]); w = pieces[0]
                pieces = [w[:k], w[k:]] + pieces[1:]
            elif lab.startswith("$APPEND_"):
                pieces.append(lab[len("$APPEND_"):])
        if tok == START:
            pieces = pieces[1:]
        elif deleted:
            pieces = pieces[1:]
        if glue and res and pieces:
            res[-1] += pieces[0]; res.extend(pieces[1:])
        else:
            res.extend(pieces)
        glue = merge
    return res
