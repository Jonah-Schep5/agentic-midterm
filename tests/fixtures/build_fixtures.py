"""Rebuild the recorded test fixtures from a populated local HTTP cache + input CSVs.

    python tests/fixtures/build_fixtures.py

Everything here comes from real API responses recorded by the collectors (data/http_cache),
trimmed to a handful of records so tests stay small and never touch the network.
"""
import csv
import glob
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
CACHE = ROOT / "data" / "http_cache"

FACULTY = ["Gugercin, Serkan", "Beattie, Christopher A.", "De Sturler, Eric", "Stamps, D S.", "Leman, Scott C.",
           "House, Leanna L.", "Crawford, Thomas D.", "Iliescu, Traian", "Driscoll, Anne R.", "Ciupe, Mihaela S."]
NSF_PIS = {"Serkan Gugercin", "Christopher A Beattie", "Dorothy S Stamps", "Scotland C Leman", "Eric de Sturler",
           "Leanna L House", "Stanca M Ciupe", "Sourav Saha"}
OPPS = [278447, 339594, 348599, 357578, 349280]
ORCID_OF = "0000-0003-4564-5999"  # Serkan Gugercin (public ORCID record)


def cached(host: str):
    for f in glob.glob(str(CACHE / host / "*" / "*.json")):
        yield json.load(open(f, encoding="utf-8"))


def main():
    rows = list(csv.DictReader(open(ROOT / "authors.csv", encoding="utf-8-sig")))
    keep = [r for r in rows if r["Author"] in FACULTY]
    postdoc = next(r for r in rows if r["Department"] == "Mathematics" and "Postdoc" in r["Rank"])
    keep.append(postdoc)
    with open(OUT / "authors.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in keep:
            w.writerow(r | {"Gender": ""})  # not needed by the pipeline
    ids = {r["Scopus ID"] for r in keep}

    z = zipfile.ZipFile(ROOT / "publications.csv.zip")
    reader = csv.DictReader(io.TextIOWrapper(z.open("publications.csv"), encoding="utf-8-sig"))
    per: dict[str, int] = {}
    pubs = []
    for r in reader:
        mine = [i for i in (x.strip() for x in r["Author(s) ID"].split(";")) if i in ids]
        if not mine or int(r["Year"] or 0) < 2016 or per.get(mine[0], 0) >= 12:
            continue
        per[mine[0]] = per.get(mine[0], 0) + 1
        r["Abstract"] = r["Abstract"][:700]
        pubs.append(r)
    with open(OUT / "publications.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pubs[0]))
        w.writeheader()
        w.writerows(pubs)

    nsf = {}
    for e in cached("api.nsf.gov"):
        for a in e["data"]["response"].get("award", []):
            names = {a.get("pdPIName")} | {x.rsplit(" ", 1)[0] for x in a.get("coPDPI") or []}
            if names & NSF_PIS:
                a["abstractText"] = (a.get("abstractText") or "")[:1500]
                nsf[a["id"]] = a
    json.dump({"response": {"award": list(nsf.values())}}, open(OUT / "nsf_awards.json", "w"), indent=1)

    opps = {}
    for e in cached("api.grants.gov"):
        d = e["data"].get("data") or {}
        if isinstance(d, dict) and d.get("id") in OPPS:
            opps[d["id"]] = e["data"]
    json.dump(list(opps.values()), open(OUT / "grantsgov_fetch.json", "w"), indent=1)

    for e in cached("pub.orcid.org"):
        if ORCID_OF in e["url"]:
            json.dump(e["data"], open(OUT / "orcid_activities.json", "w"), indent=1)
            break

    nih = []
    for e in cached("api.reporter.nih.gov"):
        for r in e["data"].get("results", []):
            if any(p.get("last_name", "").lower() in ("ciupe", "crawford") for p in r.get("principal_investigators") or []):
                r["abstract_text"] = (r.get("abstract_text") or "")[:1200]
                nih.append(r)
    json.dump({"meta": {"total": len(nih)}, "results": nih[:6]}, open(OUT / "nih_projects.json", "w"), indent=1)
    print(f"authors={len(keep)} pubs={len(pubs)} nsf={len(nsf)} opps={len(opps)} nih={len(nih[:6])}")


if __name__ == "__main__":
    main()
