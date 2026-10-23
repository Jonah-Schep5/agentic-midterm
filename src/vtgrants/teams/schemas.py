"""Typed objects passed between pipeline stages. Agents exchange only these schemas, never
free prose, so code can check every field (R17, R24, R36, R38)."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------- requirement set (R17, R34)
class Cited(BaseModel):
    """An extracted value plus the verbatim solicitation span it came from."""
    value: Any = None
    span: str = ""
    span_verified: bool = False   # set by code, never by a model


class Competency(BaseModel):
    id: str = ""                  # c1..cn, assigned by code after the merge
    name: str
    description: str = ""
    span: str = ""
    span_verified: bool = False
    sources: list[str] = Field(default_factory=list)   # which extractors produced it
    disputed: bool = False
    # research: expertise a team member must evidence. process: something the proposal must do
    # (generate pilot data, be innovative, translate findings) that no publication record can
    # staff; it stays in the requirements but drives no retrieval query and no coverage check.
    kind: Literal["research", "process"] = "research"
    # any-of group: research competencies sharing a group label are alternatives (a program that
    # "supports research in A, B or C"); the team must cover at least one of them. Empty = this
    # competency is required on its own.
    group: str = ""

    @field_validator("kind", mode="before")
    @classmethod
    def _kind(cls, v):
        return "process" if str(v or "").strip().lower() == "process" else "research"

    @field_validator("group", mode="before")
    @classmethod
    def _group(cls, v):
        return " ".join(str(v or "").split())


class RequirementSet(BaseModel):
    topic_areas: list[Cited] = Field(default_factory=list)
    competencies: list[Competency] = Field(default_factory=list)
    pi_eligibility: Cited = Field(default_factory=Cited)          # value: free-text rule or None
    pi_allowed_stages: Optional[list[str]] = None                 # derived by code from the rule
    limited_submission: Cited = Field(default_factory=lambda: Cited(value=False))
    cost_share: Cited = Field(default_factory=lambda: Cited(value=False))
    budget_ceiling: Cited = Field(default_factory=Cited)          # USD per award
    deadline: Cited = Field(default_factory=Cited)                # ISO date or None (rolling)
    max_personnel: Cited = Field(default_factory=Cited)           # stated senior-personnel cap

    def staffed(self) -> list[Competency]:
        """The competencies a team must cover with evidenced expertise. Process requirements are
        left out; if every competency is tagged process, all are kept so there is something to staff."""
        return [c for c in self.competencies if c.kind == "research"] or list(self.competencies)


class Disagreement(BaseModel):
    field: str
    a: Any = None
    b: Any = None
    note: str = ""


class Extraction(BaseModel):
    extractor_a: str
    extractor_b: str
    a: RequirementSet
    b: Optional[RequirementSet] = None          # None when no second family is available (degraded)
    merged: RequirementSet
    disagreements: list[Disagreement] = Field(default_factory=list)
    document: str                                                 # the text spans were checked against


# ---------------------------------------------------------------- coverage matrix (R35)
class CoverageEntry(BaseModel):
    faculty_id: str
    competency_id: str
    level: int = 0                # rubric: 0 none, 1 tangential, 2 substantial, 3 primary focus
    record_id: Optional[str] = None
    span: str = ""
    covered: bool = False         # set by code: level >= 2 AND span verified AND author linked
    check: str = ""               # why code accepted / rejected the entry
    judge: str = ""


# ---------------------------------------------------------------- drafts (R36, R37)
class Evidence(BaseModel):
    competency_id: str
    record_id: str
    span: str


class DraftMember(BaseModel):
    faculty_id: str
    role: str = "member"
    evidence: list[Evidence] = Field(default_factory=list)


class Draft(BaseModel):
    members: list[DraftMember]
    leader: Optional[str] = None

    def ids(self) -> list[str]:
        return sorted(m.faculty_id for m in self.members)


# ---------------------------------------------------------------- critique (R38)
FindingType = Literal["weakest_evidence", "removable_member", "misextraction", "unsupported_span"]


class Finding(BaseModel):
    type: FindingType
    member: Optional[str] = None
    record_id: Optional[str] = None
    field: Optional[str] = None
    competency_id: Optional[str] = None
    reason: str = ""
    confidence: float = 0.5
    confirmed: Optional[bool] = None   # set by code
    check: str = ""                    # what code found


class DraftCritique(BaseModel):
    label: str
    status: Literal["findings", "no_falsifying_evidence", "abstain"] = "findings"
    findings: list[Finding] = Field(default_factory=list)
    abstain_reason: str = ""


class Critique(BaseModel):
    drafts: list[DraftCritique] = Field(default_factory=list)


# ---------------------------------------------------------------- justification (R24, R25)
class Claim(BaseModel):
    member: str
    text: str
    record_id: str
    span: str
    competency_id: Optional[str] = None


class Justification(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


# ---------------------------------------------------------------- dissent (R41)
class DissentEntry(BaseModel):
    kind: Literal["unresolved_finding", "draft_difference", "extractor_disagreement", "critic_abstention",
                  "leader_disagreement", "unsupported_claim", "degraded"]
    detail: str
    record_ids: list[str] = Field(default_factory=list)
    members: list[str] = Field(default_factory=list)
    confidence: Optional[float] = None
