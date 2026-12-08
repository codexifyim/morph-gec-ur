"""Coarse edit FAMILIES derived from a GECToR label string (no tagger needed).

Used for (a) an auxiliary classification head (multi-task regularisation of the
10k-way sparse label softmax) and (b) error analysis. Urdu closed-class words
are listed explicitly so APPEND/REPLACE labels can be split into
function-word vs. content-word edits.
"""
PUNCT = set("۔،؟!?.,;:؛-—()\"'«»")
FUNC = set("""ہے ہیں ہو ہوں ہوتا ہوتی ہوتے تھا تھی تھے تھیں رہا رہی رہے رہیں گا گی گے گیا گئی گئے
کا کی کے کہ کو سے میں پر پہ نے تک بھی ہی تو اور یا کر کرے کریں یہ وہ اس ان ہم آپ تم میں مجھے ہمیں
اسے انہیں جو جس جب اگر لیکن مگر نہ نہیں ایک کوئی""".split())
FAMILIES = ["KEEP", "DELETE", "SFX", "REPLACE_FUNC", "REPLACE_OTHER", "APPEND_PUNCT",
            "APPEND_FUNC", "APPEND_OTHER", "MERGE", "SPLIT", "OTHER"]
FAM2ID = {f: i for i, f in enumerate(FAMILIES)}


def label_family(label: str) -> str:
    if label == "$KEEP":
        return "KEEP"
    if label == "$DELETE":
        return "DELETE"
    if label.startswith("$TRANSFORM"):
        return "SFX"
    if label.startswith("$REPLACE_"):
        return "REPLACE_FUNC" if label[9:] in FUNC else "REPLACE_OTHER"
    if label.startswith("$APPEND_"):
        w = label[8:]
        return "APPEND_PUNCT" if w in PUNCT else ("APPEND_FUNC" if w in FUNC else "APPEND_OTHER")
    if label.startswith("$MERGE"):
        return "MERGE"
    if label.startswith("$SPLIT"):
        return "SPLIT"
    return "OTHER"


def family_id(label: str) -> int:
    return FAM2ID[label_family(label)]
