"""DiMi (Dictionary of Moral-Indicating Words; Becker et al., 2026): loading and matching for the analysis notebooks.

* Full dictionary: the sheets "Positive" and "Negative" of the lemmatised lists in ``data/dimi`` (~3,000 entries in
  German); the "Selection" sheets are subsets and are not used.
* Entries documented as translation or lemmatisation errors in ``data/dimi/dimi_errors.csv`` are removed (e.g. en
  *would* <- *Würde*, fr *avoir* <- *aurait* <- *Würde*, de *wahr* <- *wahren*). See the ``explanation`` column there.
* Matching: passages are tokenised and lemmatised with simplemma (lower case); multi-word entries are matched as lemma
  n-grams; every entry is counted once per passage.
"""
import re
from pathlib import Path

import pandas as pd
import simplemma

DIMI_DIR = Path(__file__).resolve().parents[2] / "data/dimi"
ERRORS_PATH = DIMI_DIR / "dimi_errors.csv"
TOKEN_RE = re.compile(r"\w+(?:[-']\w+)*", re.UNICODE)
SHEETS = ("positive", "negative")


def load_errors() -> pd.DataFrame:
    """The documented translation / lemmatisation errors (one row per removed entry)."""
    return pd.read_csv(ERRORS_PATH)


def load_dimi(lang: str, drop_errors: bool = True) -> dict:
    """Lemma n-gram (tuple, lower case) -> entry name (str) for the full DiMi of one language."""
    sheets = pd.read_excel(DIMI_DIR / f"Moralization-Dictionary_{lang.upper()}_lemmatized.xlsx", sheet_name=None,
                           header=None)
    entries = pd.concat([df[0] for name, df in sheets.items() if name.lower() in SHEETS])
    keys = {tuple(TOKEN_RE.findall(e.lower())) for e in entries.dropna().astype(str)} - {()}
    if drop_errors:
        errors = load_errors()
        drop = {tuple(e.split()) for e in errors.loc[errors["language"] == lang, "matched_entry"]}
        missing = drop - keys
        assert not missing, f"error list entries not in the {lang} dictionary: {missing}"
        keys -= drop
    return {k: " ".join(k) for k in keys}


_CACHE: dict = {}


def _dimi(lang: str, drop_errors: bool) -> tuple:
    if (lang, drop_errors) not in _CACHE:
        d = load_dimi(lang, drop_errors)
        _CACHE[(lang, drop_errors)] = (d, max(map(len, d)))
    return _CACHE[(lang, drop_errors)]


def lemmas(text: str, lang: str) -> list:
    return [simplemma.lemmatize(t, lang=lang).lower() for t in TOKEN_RE.findall(text)]


def dimi_hits(text: str, lang: str, drop_errors: bool = True) -> list:
    """Sorted list of the DiMi entries occurring in the text (each entry once)."""
    grams, max_n = _dimi(lang, drop_errors)
    lem = lemmas(text, lang)
    return sorted({grams[tuple(lem[i:i + n])] for n in range(1, max_n + 1) for i in range(len(lem) - n + 1)
                   if tuple(lem[i:i + n]) in grams})


def dimi_occurrences(text: str, lang: str, drop_errors: bool = True) -> int:
    """Number of DiMi matches in the text, counting repeated occurrences (used for DiMi density in 6.1)."""
    grams, max_n = _dimi(lang, drop_errors)
    lem = lemmas(text, lang)
    return sum(tuple(lem[i:i + n]) in grams for n in range(1, max_n + 1) for i in range(len(lem) - n + 1))
