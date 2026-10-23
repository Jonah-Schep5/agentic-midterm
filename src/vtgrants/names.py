"""Person-name parsing and comparison for entity resolution.

Handles 'Last, First M.', 'First M. Last', 'LAST, FIRST M', accents, suffixes,
nicknames, middle initials, and hyphenated surnames.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

NICKNAMES = {
    "andy": "andrew", "drew": "andrew", "tim": "timothy", "bill": "william", "will": "william",
    "bil": "william", "liz": "elizabeth", "beth": "elizabeth", "mike": "michael", "tom": "thomas",
    "rob": "robert", "bob": "robert", "bobby": "robert", "dan": "daniel", "danny": "daniel",
    "joe": "joseph", "matt": "matthew", "nick": "nicholas", "jim": "james", "jimmy": "james",
    "dave": "david", "steve": "steven", "stephen": "steven", "chris": "christopher",
    "kate": "katherine", "katie": "katherine", "kathy": "katherine", "catherine": "katherine",
    "jon": "jonathan", "ben": "benjamin", "sam": "samuel", "alex": "alexander",
    "tony": "anthony", "ed": "edward", "ted": "edward", "rick": "richard", "dick": "richard",
    "greg": "gregory", "jeff": "jeffrey", "geoff": "jeffrey", "sue": "susan", "pat": "patrick",
    "ken": "kenneth", "larry": "lawrence", "jen": "jennifer", "jenny": "jennifer", "don": "donald",
    "ron": "ronald", "pete": "peter", "phil": "philip", "zach": "zachary", "zack": "zachary",
}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "phd", "md"}


def ascii_fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


@dataclass(frozen=True)
class PersonName:
    last: str               # normalized, hyphens kept
    given: tuple[str, ...]  # normalized given-name tokens (first, middle...)

    @property
    def first(self) -> str:
        return self.given[0] if self.given else ""

    @property
    def last_parts(self) -> set[str]:
        return {self.last, *self.last.split("-")} if "-" in self.last else {self.last}

    def key(self) -> str:
        return f"{self.last}|{self.first[:1]}"


def _clean(s: str) -> str:
    s = ascii_fold(s or "").lower()
    s = re.sub(r"\([^)]*\)", " ", s)             # '(123456)' scopus ids, '(Rebecca)'
    s = re.sub(r"[\"“”]([^\"“”]*)[\"“”]", " ", s)  # quoted nicknames: Wenjun "Rebecca" Cai
    s = s.replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z,.\-\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_name(raw: str, order: str = "auto") -> PersonName:
    """order: 'auto' (comma => 'Last, First'), 'first_last', or 'last_first'."""
    s = _clean(raw)
    if order == "last_first" or (order == "auto" and "," in s):
        last, _, first = s.partition(",")
    else:
        toks = s.replace(",", " ").split()
        toks = [t for t in toks if t.strip(".") not in SUFFIXES]
        if not toks:
            return PersonName("", ())
        # keep lowercase particles with the surname: 'van der Waals'
        i = len(toks) - 1
        while i > 1 and toks[i - 1] in {"van", "von", "de", "der", "del", "da", "la", "le", "di"}:
            i -= 1
        last, first = " ".join(toks[i:]), " ".join(toks[:i])
    given = [t for t in re.split(r"[\s.]+", first) if t and t not in SUFFIXES]
    # split fused initials like 'jr' only when all consonants? keep simple: 'j.r.' already split
    last = re.sub(r"[\s.]+", " ", last).strip()
    last_toks = [t for t in last.split() if t not in SUFFIXES]
    last = " ".join(last_toks).replace(" - ", "-")
    return PersonName(last, tuple(given))


def canon_given(tok: str) -> str:
    return NICKNAMES.get(tok, tok)


def given_compat(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[bool, str]:
    """Compare given-name token lists. Returns (compatible, strength) where strength is
    'full' (same full first name), 'initial' (one side only an initial), 'middle'
    (one uses the other's middle name), or '' when incompatible."""
    if not a or not b:
        return False, ""
    fa, fb = canon_given(a[0]), canon_given(b[0])
    # 'Shu-Ming' == 'Shu Ming' == 'Shuming'
    ja, jb = ("".join(t for t in g if len(t) > 1).replace("-", "") for g in (a, b))
    if len(ja) > 1 and ja == jb and ("-" in "".join(a + b) or len(a) != len(b)):
        return True, "full"
    if len(fa) > 1 and len(fb) > 1:
        # no prefix matching: 'Hong' vs 'Hongxiao' are different people; nicknames go via NICKNAMES
        if fa == fb:
            ok = _middles_ok(a[1:], b[1:])
            return ok, "full" if ok else ""
        # goes by middle name: 'Daniel Crawford' vs 'Thomas Daniel Crawford'
        if len(b) > 1 and canon_given(b[1]) == fa or len(a) > 1 and canon_given(a[1]) == fb:
            return True, "middle"
        return False, ""
    if fa[0] == fb[0]:
        return _middles_ok(a[1:], b[1:]), "initial"
    return False, ""


def _middles_ok(ma: tuple[str, ...], mb: tuple[str, ...]) -> bool:
    # middle initials may be absent on one side; if both present, first letters must agree
    if ma and mb:
        return ma[0][0] == mb[0][0]
    return True


def last_compat(a: PersonName, b: PersonName) -> bool:
    if a.last == b.last:
        return True
    if a.last.replace("-", " ") == b.last.replace("-", " ") or a.last.replace(" ", "") == b.last.replace(" ", ""):
        return True
    # hyphenated surname vs one of its parts: 'Smith-Jones' ~ 'Jones'
    return bool(("-" in a.last or "-" in b.last) and (a.last_parts & b.last_parts))


def name_similarity(a: PersonName, b: PersonName) -> tuple[float, str]:
    """0..1 score and a basis label."""
    if not last_compat(a, b):
        return 0.0, ""
    ok, strength = given_compat(a.given, b.given)
    if not ok:
        return 0.0, ""
    base = {"full": 1.0, "middle": 0.8, "initial": 0.7}[strength]
    if a.last != b.last:
        base -= 0.1  # hyphen-part match
    return base, f"name:{strength}"
