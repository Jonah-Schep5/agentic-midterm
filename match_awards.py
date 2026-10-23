"""Cross-reference authors.csv (VT College of Science faculty) with the VT Research
Office prestigious-awards table and National Academies member list.

Matching rule: last name must match exactly (accent/punctuation-insensitive) AND
first name must be compatible (same first token, or one is an initial/prefix of the
other). A name match is only *confirmed* when the unit also agrees:
  - awards table: listed College == author's College ("College of Science")
  - academies table: listed Department(s) include the author's Department
Name matches whose unit disagrees go to review_unmatched.csv instead.
"""
import csv, json, re, sys, unicodedata, urllib.request
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).parent
AWARDS_URL = "https://www.research.vt.edu/impact-recognition/prestigious-awards.html"
NAM_URL = "https://www.research.vt.edu/impact-recognition/national-academy-members.html"

# Nicknames seen in the source tables
NICK = {"andy": "andrew", "tim": "timothy", "bil": "william", "bill": "william",
        "mike": "michael", "tom": "thomas", "rob": "robert", "bob": "robert",
        "dan": "daniel", "joe": "joseph", "matt": "matthew", "nick": "nicholas"}


class TableParser(HTMLParser):
    """Collect every <table> with the nearest preceding heading/button text."""
    HEADS = ("h2", "h3", "h4", "button", "summary")

    def __init__(self):
        super().__init__()
        self.tables, self.row, self.cell, self.in_head, self.head = [], None, None, False, ""

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append({"section": self.head, "rows": []})
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = ""
        elif tag == "br" and self.cell is not None:
            self.cell += "; "
        elif tag in self.HEADS:
            self.in_head, self.head = True, ""

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.row is not None and self.cell is not None:
            self.row.append(re.sub(r"\s+", " ", self.cell).strip("; ").strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.tables:
                self.tables[-1]["rows"].append(self.row)
            self.row = None
        elif tag in self.HEADS:
            self.in_head = False

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data
        elif self.in_head:
            self.head += data.strip()


def fetch_tables(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    p = TableParser()
    p.feed(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    return [t for t in p.tables if len(t["rows"]) > 1]


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"\*+", "", s)
    s = re.sub(r"[\"'“”‘’()]", " ", s.lower())
    s = re.sub(r"[^a-z\s,.-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def split_name(raw):
    """Return (last, [given tokens]) for 'Last, First M.' or 'First M. Last'."""
    s = norm(raw)
    s = re.sub(r",?\s*\b(jr|sr|ii|iii)\b\.?", "", s)
    if "," in s:
        last, first = [x.strip() for x in s.split(",", 1)]
    else:
        parts = s.split()
        last, first = parts[-1], " ".join(parts[:-1])
    given = [t for t in re.split(r"[\s.]+", first) if t]
    return last.replace(".", ""), given


def first_compatible(a, b):
    if not a or not b:
        return False
    x, y = NICK.get(a[0], a[0]), NICK.get(b[0], b[0])
    if x == y:
        return True
    # initial vs full name ("E S" vs "E. Scott" / "Eric")
    return (len(x) == 1 or len(y) == 1) and x[0] == y[0]


def middle_compatible(src_given, author_given):
    """Faculty who go by their middle name, e.g. 'Crawford, Daniel' = 'Crawford, Thomas D.'"""
    return (len(src_given) >= 1 and len(author_given) >= 2
            and len(src_given[0]) > 1 and author_given[1][0] == src_given[0][0]
            and (len(author_given[1]) == 1 or author_given[1] == src_given[0]))


# VT award text -> NRC award name as spelled in nrc_awards.csv (None = not on NRC list)
NRC_CROSSWALK = [
    (r"national academy of science|member of the national academy of sciences", "NAS Members"),
    (r"national academy of engineering|nae member", "NAE Members"),
    (r"\(career\)", "Faculty Early Career Development (CAREER) Award*"),
    (r"presidential early career", "Presidential Early Career Awards for Scientists and Engineers (PECASE)"),
    (r"sloan research", "Sloan Research Fellowship"),
    (r"aaas|advancement of science", "AAAS Fellows"),
    (r"guggenheim", "Guggenheim Fellowship"),
    (r"fulbright", "Fulbright Awards"),
    (r"humboldt research fellowship", "Humboldt Research Fellowships*"),
    (r"cottrell scholar", "Cottrell Scholar Awards*"),
    (r"association for psychological science fellow", "APS Fellows"),
    (r"^apa fellow|american psychological association fellow", "Fellow Status*"),
    (r"dobzhansky", "Theodosius Dobzhansky Prize"),
    (r"elliott coues", "Elliott Coues Award"),
    (r"schuchert", "Charles Schuchert Award"),
    (r"dahlquist", "Germund Dahlquist Prize"),
    (r"gordon bell", "Gordon Bell Prize"),
    (r"donath", "Young Scientist Award (Donath Medal)"),
    (r"chiang ching-kuo", "CCK Scholar and Research Grants"),
    (r"optical society of america fellow", None),
    (r"statistics in physical engineering sciences", None),
]
NRC_NOTES = {
    "fellow": "Awarding society not stated on VT page; cannot map to NRC list",
    "research grants": "Awarding body not stated on VT page (possibly CCK Foundation); cannot map to NRC list",
}


def nrc_lookup(award, nrc_rows):
    a = award.lower().strip()
    if a in NRC_NOTES:
        return {"NRC Award": "", "NRC Organization": "", "NRC Designation": "", "NRC Note": NRC_NOTES[a]}
    for pat, nrc_name in NRC_CROSSWALK:
        if re.search(pat, a):
            if nrc_name is None:
                return {"NRC Award": "", "NRC Organization": "", "NRC Designation": "",
                        "NRC Note": "Not on NRC prestigious/highly prestigious list"}
            hit = next(r for r in nrc_rows if r["NRC Award"] == nrc_name)
            return {"NRC Award": hit["NRC Award"].rstrip("*"), "NRC Organization": hit["NRC Organization"].rstrip("*"),
                    "NRC Designation": hit["NRC Designation"], "NRC Note": ""}
    return {"NRC Award": "", "NRC Organization": "", "NRC Designation": "", "NRC Note": "No crosswalk entry"}


# Academy membership verified against the NAS / NAE online member directories
ACADEMY_DIRECTORY = {
    ("bodnar", "National Academy of Sciences"): ("NAS 2023, Section 15 Geology", "https://www.nasonline.org/directory-entry/robert-j-bodnar-k6vakm/"),
    ("dove", "National Academy of Sciences"): ("NAS 2012", "https://www.nasonline.org/directory-entry/patricia-m-dove-yczl9j/"),
    ("xiao", "National Academy of Sciences"): ("NAS 2023", "https://www.nasonline.org/directory-entry/shuhai-xiao-xtqxdk/"),
}


def depts(cell):
    return {norm(re.sub(r"\(.*?\)", "", d)) for d in cell.split(";") if d.strip()}


def main():
    authors = list(csv.DictReader(open(HERE / "authors.csv", encoding="utf-8-sig")))
    by_last = {}
    for a in authors:
        last, given = split_name(a["Author"])
        a["_last"], a["_given"] = last, given
        by_last.setdefault(last, []).append(a)
        # hyphenated surnames: also index each part
        for part in last.split("-") if "-" in last else []:
            by_last.setdefault(part, []).append(a)

    records = []  # (source, section, name, unit, award, designation, year)
    for t in fetch_tables(AWARDS_URL):
        for r in t["rows"][1:]:
            if len(r) >= 5:
                records.append(("VT Prestigious Awards", t["section"], r[0], r[1], r[2], r[3], r[4]))
    for t in fetch_tables(NAM_URL):
        for r in t["rows"][1:]:
            if len(r) >= 3:
                records.append(("VT National Academy Members", t["section"], r[0], r[1], r[2],
                                "Highly Prestigious", ""))
    json.dump(records, open(HERE / "vt_source_rows.json", "w"), indent=1)

    nrc_rows = list(csv.DictReader(open(HERE / "nrc_awards.csv", encoding="utf-8")))

    matched, review = [], []
    for src, section, name, unit, award, desig, year in records:
        last, given = split_name(name)
        cands = by_last.get(last, [])
        first_hits = [a for a in cands if first_compatible(given, a["_given"])]
        # Middle-name matching only as a fallback, never when a first-name match exists
        mid_hits = [] if first_hits else [a for a in cands if middle_compatible(given, a["_given"])]
        for a in first_hits + mid_hits:
            name_basis = "first name" if a in first_hits else "middle name"
            if src == "VT Prestigious Awards":
                unit_ok = norm(unit) == norm(a["College"])
            else:
                unit_ok = norm(a["Department"]) in depts(unit)
            if name_basis == "middle name" and not unit_ok:
                continue  # too weak to be worth reviewing
            row = {
                "Author": a["Author"], "Scopus ID": a["Scopus ID"], "Department": a["Department"],
                "Rank": a["Rank"], "Source": src, "Source Section": section,
                "Source Name": name, "Source Unit": unit, "Award": award,
                "VT Designation": desig, "Year": year,
                "Match Basis": ("name+college" if src.endswith("Awards") else "name+department")
                               + ("" if name_basis == "first name" else " (goes by middle name)"),
            }
            row.update(nrc_lookup(award, nrc_rows))
            row["Designation Agrees"] = ("" if not row["NRC Designation"]
                                         else str(row["NRC Designation"] == desig))
            academy = ("National Academy of Sciences" if row["NRC Award"] == "NAS Members"
                       else "National Academy of Engineering" if row["NRC Award"] == "NAE Members" else "")
            ver = ACADEMY_DIRECTORY.get((a["_last"], academy)) if academy else None
            row["Academy Directory Check"] = ver[0] if ver else ("NOT FOUND" if academy else "")
            row["Academy Directory URL"] = ver[1] if ver else ""
            (matched if unit_ok else review).append(row)

    # The awards page re-lists academy members every year (2023-2026). Keep one row
    # per person+academy+source, using the earliest year listed.
    def dedupe(rows):
        out = {}
        for r in sorted(rows, key=lambda r: r["Year"] or "9999"):
            acad = r["NRC Award"] in ("NAS Members", "NAE Members")
            k = (r["Scopus ID"], r["Source"], r["NRC Award"] if acad else r["Award"], "" if acad else r["Year"])
            out.setdefault(k, r)
        return sorted(out.values(), key=lambda r: (r["Author"], r["Year"]))

    matched, review = dedupe(matched), dedupe(review)
    fields = list(matched[0].keys())
    for fname, rows in (("faculty_awards_matched.csv", matched), ("review_unmatched.csv", review)):
        with open(HERE / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows)

    # One row per matched faculty member
    summary = {}
    for r in matched:
        s = summary.setdefault(r["Scopus ID"], {
            "Author": r["Author"], "Scopus ID": r["Scopus ID"], "Department": r["Department"],
            "Rank": r["Rank"], "National Academy": set(), "Highly Prestigious (NRC)": 0,
            "Prestigious (NRC)": 0, "Not on NRC list": 0, "Awards": []})
        if r["Academy Directory Check"] not in ("", "NOT FOUND"):
            s["National Academy"].add(r["NRC Award"].replace(" Members", ""))
        if r["Source"] == "VT National Academy Members" and any(
                x["Scopus ID"] == r["Scopus ID"] and x["Source"] != r["Source"] and x["NRC Award"] == r["NRC Award"]
                for x in matched):
            continue  # same membership already counted from the awards table
        key = {"Highly Prestigious": "Highly Prestigious (NRC)", "Prestigious": "Prestigious (NRC)"}.get(
            r["NRC Designation"], "Not on NRC list")
        s[key] += 1
        s["Awards"].append(f"{r['Award']} ({r['Year']})" if r["Year"] else r["Award"])
    with open(HERE / "faculty_awards_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(summary.values())).keys()))
        w.writeheader()
        for s in sorted(summary.values(), key=lambda s: s["Author"]):
            w.writerow({**s, "National Academy": "; ".join(sorted(s["National Academy"])),
                        "Awards": "; ".join(s["Awards"])})

    print(f"{len(records)} source rows; {len(matched)} confirmed matches "
          f"({len(summary)} faculty); {len(review)} need review", file=sys.stderr)


if __name__ == "__main__":
    main()
