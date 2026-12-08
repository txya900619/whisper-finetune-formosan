import re

# Every punctuation/symbol character that actually occurs in the `text` column of
# formospeech/ntu_formosan_corpus, formospeech/ilrdf_dicts, formospeech/klokah and
# formospeech/ithuan_formosan (checked against a full scan of all 42 dialects) is one of
# these five ASCII sentence-punctuation marks (all confirmed via a mid-word-occurrence
# scan across the whole corpus to never appear attached to letters on both sides - i.e.
# never used as part of a word). Deliberately NOT included:
# - U+2303 (⌃): a meaningful orthographic marker, not punctuation - stripping it (as
#   transformers' BasicTextNormalizer would, since its category is Unicode Symbol) silently
#   splits a word in two (e.g. "mimi⌃mi" -> "mimi mi").
# - ':' (colon): in Saisiyat (xsy, in both ilrdf_dicts and klokah) it marks vowel length,
#   e.g. "bae:iw", "sapi:ihin" - a scan found it mid-word ~77-80% of the time there, not
#   used as sentence punctuation. Stripping it would merge/corrupt those words exactly
#   like the U+2303 case.
_PUNCT_RE = re.compile(r"[.,!?;]")


def normalize_formosan_text(text: str) -> str:
    """Lowercase and strip known sentence punctuation for WER/CER comparison.

    Unlike transformers' BasicTextNormalizer - which strips every Unicode
    punctuation/symbol/mark character - this only touches the fixed, known-safe set of
    punctuation above, so it can't accidentally eat a meaningful symbol that happens to
    fall into some Unicode punctuation/symbol category.
    """
    text = _PUNCT_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()
