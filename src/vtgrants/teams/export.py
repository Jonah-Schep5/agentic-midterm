"""Export of a build: team, justification, citations and dissent record (R15, R41).

Only short quoted spans and links are exported, never full abstracts, so Scopus-derived text is
not redistributed beyond citation-length quotation (R9)."""
from __future__ import annotations

import json


def any_of_groups(competencies: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in competencies:
        if c.get("group"):
            out.setdefault(c["group"], []).append(c["name"])
    return out


def to_json(build: dict) -> str:
    res = build.get("result") or {}
    out = {
        "build_id": build["build_id"], "status": build["status"], "stale": bool(build.get("stale")),
        "needs_review": bool(build.get("needs_review")), "created_at": build["created_at"],
        "solicitation": res.get("solicitation") or {"number": build["opp_number"], "version": build["opp_version"],
                                                     "title": build.get("opp_title")},
        "requirements": build.get("requirements"),
        "team": res.get("team"), "leader": res.get("leader"),
        "claims": [{k: c.get(k) for k in ("member", "competency", "text", "record_id", "record_title", "record_year",
                                          "record_url", "span")} for c in res.get("claims", [])],
        "dissent": res.get("dissent"), "abstained": res.get("abstained"), "reasons": res.get("reasons"),
        "degraded": res.get("degraded"), "cost_usd": res.get("cost_usd"), "elapsed_s": res.get("elapsed_s"),
        "weights": res.get("weights"), "rules_only": bool(res.get("rules_only")),
        "model_stages": res.get("model_stages"),
        "full_text": (build.get("run_log") or {}).get("full_text"),
    }
    return json.dumps(out, indent=1, default=str)


def to_markdown(build: dict) -> str:
    res = build.get("result") or {}
    sol = res.get("solicitation") or {"number": build["opp_number"], "version": build["opp_version"],
                                      "title": build.get("opp_title")}
    L = [f"# Team for {sol['title']}", "",
         f"Solicitation {sol['number']} (version {sol['version']})"
         + (f", closes {sol.get('close_date')}" if sol.get("close_date") else "")
         + (f" — {sol['url']}" if sol.get("url") else ""),
         f"Build `{build['build_id']}` · status **{build['status']}** · {build['created_at']}"
         + (" · **STALE: the solicitation was amended after this build**" if build.get("stale") else ""),
         f"Elapsed {res.get('elapsed_s')} s · LLM cost ${res.get('cost_usd') or 0:.4f}"]
    ftl = (build.get("run_log") or {}).get("full_text") or {}
    if ftl.get("chars"):
        L.append(f"Requirements read from the grants.gov synopsis and the full announcement ({ftl['source']}: {ftl['url']})")
    elif ftl:
        L.append(f"Requirements read from the grants.gov synopsis only ({ftl.get('note') or 'no full announcement found'})")
    L.append("")
    if res.get("abstained"):
        L += ["## No team returned", ""] + [f"- {r}" for r in res.get("reasons", [])]
        if res.get("uncovered"):
            L.append(f"- Uncovered competencies: {', '.join(res['uncovered'])}")
    else:
        comps = {c["id"]: c["name"] for c in res.get("competencies", [])}
        ld = res.get("leader", {})
        if res.get("rules_only"):
            L += ["> **Rules-only build:** no model judgment reached this team; treat it as a keyword-match "
                  "shortlist, not a vetted team.", ""]
        L += ["## Team", "", "| Member | Department | Role | Competencies | h5 | Prior PI awards | Active awards | Metrics refreshed |",
              "|---|---|---|---|---|---|---|---|"]
        for m in res.get("team", []):
            mt = m["metrics"]
            L.append(f"| {m['name']} | {m['department']} | {m['role']} | {', '.join(comps.get(c, c) for c in m['competencies'])} "
                     f"| {mt.get('h5_index')} | {mt.get('pi_awards')} | {mt.get('active_awards')} | {mt.get('metrics_refreshed_at')} |")
        if res.get("process_requirements"):
            L += ["", "Process requirements (not staffed by expertise): " + "; ".join(res["process_requirements"])]
        for g, names in any_of_groups(res.get("competencies", [])).items():
            L += ["", f"Alternative research areas ({g}; covering any one is enough): " + " / ".join(names)]
        L += ["", f"**Leader:** {ld.get('reason')} (decided by: {ld.get('decided_by')})", "",
              "## Justification", ""]
        for i, c in enumerate(res.get("claims", []), 1):
            link = f" <{c['record_url']}>" if c.get("record_url") else ""
            L.append(f"{i}. {c['text']}  \n   > \"{c['span']}\"  \n   — {c.get('record_title')} ({c.get('record_year')}), "
                     f"`{c['record_id']}`{link}")
    L += ["", "## Dissent record", ""]
    ds = res.get("dissent") or []
    L += [f"- [{d['kind']}] {d['detail']}" + (f" (confidence {d['confidence']})" if d.get("confidence") is not None else "")
          for d in ds] or ["- none"]
    if build.get("needs_review"):
        L += ["", "_Flagged for human review: the dissent record is non-empty or no team was returned._"]
    return "\n".join(L) + "\n"
