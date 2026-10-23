"""Education/training-genre detection.

Embeddings match on what a text is *about*. Discipline-based education research is about
mathematics (or chemistry, physics...) and says so constantly, while research mathematicians
write about Krylov methods and rarely use the word. Without this signal, math-education
papers outrank computational mathematicians for a Computational Mathematics call. We tag
evidence items and solicitations with an education-genre flag; education evidence is
down-weighted for research solicitations and kept at full weight for education ones.
"""
from __future__ import annotations

import re

EDU_TERMS = re.compile(
    r"\b(students?|teach(ing|ers?)?|instruct(ion|ional|or|ors)|curricul(um|a|ar)|classrooms?|courses?|"
    r"pedagog\w*|learners?|K-12|undergraduates?|STEM education|education(al)? research|"
    r"professional development|workforce|training|mentor(ing|s)?|inquiry-oriented|educators?|"
    r"graduate education|broadening participation|outreach)\b", re.I)
EDU_VENUE = re.compile(r"educat|teach|PRIMUS|Mathematical Behavior|Learning|Instruction|Pedagog", re.I)
EDU_DIRECTORATES = ("EDU", "EHR", "DUE", "DGE", "DRL")


def edu_density(text: str) -> float:
    words = max(1, len(re.findall(r"\w+", text or "")))
    return 100.0 * len(EDU_TERMS.findall(text or "")) / words


def is_edu_item(title: str, abstract: str | None, venue: str | None = None, sub_agency: str | None = None) -> bool:
    if sub_agency and any(sub_agency.upper().startswith(d) or f"/{d}" in sub_agency.upper() for d in EDU_DIRECTORATES):
        return True
    if venue and EDU_VENUE.search(venue):
        return True
    return edu_density(f"{title} {title} {abstract or ''}") >= 2.0


def is_edu_solicitation(title: str, text: str) -> bool:
    if re.search(r"\b(education|educational|teacher|curricul|STEM Learning|IUSE|Scholarships?|Training|REU|RET)\b",
                 title or "", re.I):
        return True
    return edu_density(text) >= 2.5
