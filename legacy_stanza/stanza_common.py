from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Iterator, Optional

import stanza
from stanza.pipeline.core import DownloadMethod


MORPH_FEATURES = ("Number", "Gender", "VerbForm")


def build_pipeline(
    stanza_dir: str | Path,
    use_gpu: bool = True,
    processors: str = "tokenize,pos,lemma",
    pretokenized: bool = False,
    no_ssplit: bool = True,
):
    """Create a strictly offline Urdu Stanza pipeline.

    Downloading is disabled with DownloadMethod.NONE. The caller must already
    have a complete Urdu Stanza resource directory containing resources.json
    and the requested local models.
    """
    stanza_dir = str(Path(stanza_dir).expanduser().resolve())
    os.environ["STANZA_RESOURCES_DIR"] = stanza_dir

    resources = Path(stanza_dir) / "resources.json"
    if not resources.exists():
        raise FileNotFoundError(
            f"Stanza resources.json not found at {resources}. "
            "Offline mode is enforced; this script will not download it."
        )
    ur_dir = Path(stanza_dir) / "ur"
    if not ur_dir.exists():
        raise FileNotFoundError(
            f"Urdu Stanza resource directory not found at {ur_dir}. "
            "Offline mode is enforced; install/copy the Urdu models first."
        )

    return stanza.Pipeline(
        lang="ur",
        dir=stanza_dir,
        processors=processors,
        package="default",
        tokenize_pretokenized=pretokenized,
        tokenize_no_ssplit=no_ssplit,
        use_gpu=use_gpu,
        download_method=DownloadMethod.NONE,
        logging_level="WARN",
        verbose=False,
    )


def iter_processed(
    nlp,
    lines: Iterable[str],
    batch_size: int = 64,
) -> Iterator:
    """Stream lines through Stanza in batches while preserving input order."""
    # Stanza's stream() is deliberately used rather than calling nlp(line) in
    # a Python loop; this is substantially faster for large corpora.
    yield from nlp.stream((line.rstrip("\n") for line in lines), batch_size=batch_size)


def word_to_record(word):
    """Return a compact serializable morphology record for a Stanza Word."""
    return {
        "text": word.text,
        "lemma": word.lemma or "_",
        "upos": word.upos or "_",
        "feats": word.feats or "_",
    }


def parse_feats(feats: Optional[str]) -> dict[str, str]:
    if not feats or feats == "_":
        return {}
    out: dict[str, str] = {}
    for item in feats.split("|"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def morph_signature(word) -> str:
    """Compact signature used in Urdu verb transform labels.

    Only the conservative feature set is used: Number, Gender, VerbForm.
    The string contains no underscore because GECToR's verb vocabulary uses
    underscore as the source/target signature separator.
    """
    feats = parse_feats(getattr(word, "feats", None))
    values = []
    for key in MORPH_FEATURES:
        values.append(f"{key[:2]}={feats.get(key, '_')}")
    return "+".join(values)
