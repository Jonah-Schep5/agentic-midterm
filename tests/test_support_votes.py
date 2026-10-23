"""A span's first support verdict is the majority of several judge calls (TEAM_CONSISTENCY.md L8
follow-up): one borderline call no longer decides it, only a majority of the configured votes is
cached, a failed vote is skipped, and support_votes=1 is the old single call."""
import json
import re
import sqlite3

import pytest

from .teams_support import llm_settings

from vtgrants.db import SCHEMA
from vtgrants.teams.llm import LLM, BuildBudget
from vtgrants.teams.review import SupportCache, support_judge

PAIRS = [("The author's work addresses knot theory.", "We study knot invariants.", "Knots"),
         ("The author's work addresses plasma physics.", "We image galaxies.", "Galaxies")]


class SeedBackend:
    """Answers each vote by its seed: answers[seed] is the verdict for every pair (None = the call fails)."""

    def __init__(self, answers):
        self.answers, self.seeds = answers, []

    def complete(self, *, model, system, user, temperature, seed, role, thinking="on"):
        self.seeds.append((seed, temperature))
        ok = self.answers[seed]
        if ok is None:
            raise TimeoutError("judge timed out")
        n = len(re.findall(r"^\[(\d+)\] claim:", user, re.M))
        return json.dumps({"verdicts": [{"i": i, "supported": ok, "reason": f"seed {seed}"} for i in range(n)]}), 10, 5


def _judge(answers, votes=3, con=None):
    ts = llm_settings(support_votes=votes)
    be = SeedBackend(answers)
    llm = LLM(ts, BuildBudget.from_settings(ts), be)
    cache = SupportCache(con, llm) if con is not None else None
    return support_judge(llm, PAIRS, cache), be


def _con():
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA)
    return con


def test_majority_of_three_decides_and_is_cached():
    con = _con()
    out, be = _judge({0: True, 1: False, 2: True}, con=con)
    assert [ok for ok, _ in out] == [True, True] and "2 of 3 votes" in out[0][1]
    assert sorted(s for s, _ in be.seeds) == [0, 1, 2]                 # three distinct seeds
    assert [t for s, t in sorted(be.seeds)][1:] == [0.5, 0.5]          # votes after the first are sampled
    again, be2 = _judge({0: False, 1: False, 2: False}, con=con)       # cached: no new votes
    assert again == out and be2.seeds == []


def test_a_split_after_a_failed_vote_is_not_support_and_not_cached():
    con = _con()
    out, _ = _judge({0: True, 1: None, 2: False}, con=con)
    assert [ok for ok, _ in out] == [False, False] and "1 of 2 votes" in out[0][1]
    assert con.execute("SELECT COUNT(*) FROM support_cache").fetchone()[0] == 0


def test_every_vote_failing_raises():
    with pytest.raises(TimeoutError):
        _judge({0: None, 1: None, 2: None})


def test_one_vote_is_the_single_call():
    out, be = _judge({0: True}, votes=1)
    assert out == [(True, "seed 0"), (True, "seed 0")] and be.seeds == [(0, 0.0)]
