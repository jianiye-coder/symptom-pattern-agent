"""Root-cause agent ("possible drivers"): combines the person's own statistics with the stored
research evidence into hypotheses in three tiers. It never diagnoses; each hypothesis is something to
test or to discuss with a clinician.

Tier 1  Supported by your own data: a significant precursor in the log (with its numbers and dates),
        plus any studies on the same topic.
Tier 2  Supported by research, not (yet) by your data: a known driver for the symptoms that flare,
        either tracked but not standing out, or not tracked at all (with how to start tracking it).
Tier 3  Hunches worth watching: a weak signal in the log with no study behind it, or a trigger the
        person believes in that the data doesn't show yet.

A status the person set themselves (confirmed / ruled out) is never overwritten.
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

from .. import analysis, research
from .base import AgentOutput, Workspace, narrate

USER_STATUSES = {"confirmed", "ruled_out"}

# Known drivers worth checking, by the symptom that drives the person's flares.
CANDIDATES = {
    "headache": ["pressure_drop", "cycle:perimenstrual", "short_sleep", "food:red wine", "high_stress"],
    "fatigue": ["high_exertion", "short_sleep", "high_stress"],
    "brain_fog": ["high_exertion", "short_sleep", "high_stress"],
    "pain": ["pressure_drop", "short_sleep", "high_exertion"],
    "dizziness": ["short_sleep", "high_exertion"],
    "nausea": ["cycle:perimenstrual", "short_sleep"],
    "period_pain": ["cycle:perimenstrual", "high_stress"],
    "pelvic_pain": ["cycle:perimenstrual", "high_stress"],
    "back_pain": ["high_exertion", "short_sleep"],
    "joint_pain": ["pressure_drop", "high_exertion"],
    "mouth_ulcer": ["high_stress", "short_sleep"],
    "stomach_pain": ["high_stress", "short_sleep"],
}
DEFAULT_CANDIDATES = ["high_stress", "short_sleep"]

HOW_TO_TRACK = {
    "pressure_drop": "Add your city in Settings; the notebook then adds daily weather on its own.",
    "hot_day": "Add your city in Settings; the notebook then adds daily weather on its own.",
    "humid_day": "Add your city in Settings; the notebook then adds daily weather on its own.",
    "cycle:perimenstrual": "Turn on cycle tracking in Settings and log the day each period starts.",
    "high_stress": "Add a stress score when you log, for example “stress 6”.",
    "short_sleep": "Log how many hours you slept each day.",
    "high_exertion": "Log how demanding each day was, 0 to 10.",
}


def flare_symptoms(entries, fd: dict) -> list[str]:
    """Which symptoms actually reach the flare threshold, most frequent first."""
    if fd.get("symptom"):
        return [fd["symptom"]]
    thr = fd.get("threshold", 7)
    c = Counter(s for e in entries for s, v in e.symptoms.items() if v >= thr)
    return [s for s, _ in c.most_common(2)]


def candidate_topics(ws: Workspace, scan: dict) -> list[str]:
    """Topics the research agent should look up before this agent runs."""
    entries = ws.entries()
    keys = [f["exposure"] for f in scan.get("findings", [])]
    w = scan.get("strongest_non_significant")
    if w:
        keys.append(w["exposure"])
    for s in flare_symptoms(entries, ws.flare_def()):
        keys += CANDIDATES.get(s, DEFAULT_CANDIDATES)
    if ws.profile().get("cycle_applicable") is False:
        keys = [k for k in keys if not k.startswith("cycle:")]
    out = []
    for k in keys:
        if k not in out:
            out.append(k)
    return out


def _papers(ws: Workspace, key: str) -> list[dict]:
    return [{k: p.get(k) for k in ("id", "cite", "title", "year", "level", "url")}
            for p in ws.store.evidence(ws.user_id, topic=key)][:3]


def _numbers(f: dict) -> dict:
    return {k: f.get(k) for k in ("flares_after_exposed", "n_exposed", "flares_after_unexposed", "n_unexposed",
                                  "rate_exposed_pct", "rate_unexposed_pct", "risk_difference", "ci95_risk_difference",
                                  "p_adjusted", "lag_text") if f.get(k) is not None}


class RootCauseAgent:
    name = "root_cause"

    def run(self, ws: Workspace, scan: dict, lon: Optional[dict] = None) -> AgentOutput:
        entries = ws.entries()
        fd = ws.flare_def()
        tracked = set(analysis.exposure_series(entries))
        existing = {h["key"]: h for h in ws.store.hypotheses(ws.user_id)}
        found = {f["exposure"]: f for f in scan.get("findings", [])}
        made: list[tuple[str, int, str, dict]] = []

        for exp, f in found.items():
            short = analysis.exposure_short(exp)
            made.append((f"driver:{exp}", 1, "supported", {
                "exposure": exp,
                "title": (f"Flares tend to fall on {short}" if f["lag_text"] == "same day"
                          else f"Flares tend to follow {short}"),
                "statement": (f"A flare came {'the same day' if f['lag_text'] == 'same day' else f['lag_text']} on "
                              f"{f['flares_after_exposed']} of {f['n_exposed']} "
                              f"{short} ({f['rate_exposed_pct']:g}%), against {f['flares_after_unexposed']} of "
                              f"{f['n_unexposed']} other days ({f['rate_unexposed_pct']:g}%). Definition: "
                              f"{analysis.exposure_label(exp)}."),
                "numbers": _numbers(f),
                "dates": f.get("evidence", [])[:3],
                "papers": _papers(ws, exp),
                "next_step": "Test it: the plan has a two-week experiment for this.",
            }))

        if scan.get("status") != "insufficient_data":
            symptoms = flare_symptoms(entries, fd)
            for exp in candidate_topics(ws, scan):
                if exp in found:
                    continue
                papers = _papers(ws, exp)
                lab = analysis.exposure_label(exp)
                about = " and ".join(s.replace("_", " ") for s in symptoms) or "flares"
                if exp in tracked:
                    r = analysis.test_association(entries, exp, fd)
                    w = r.get("result") or {}
                    nums = _numbers(w)
                    seen = (f" In your log: a flare followed {w['rate_exposed_pct']:g}% of days with it vs "
                            f"{w['rate_unexposed_pct']:g}% without (adjusted p {w['p_adjusted']}), not clear yet."
                            if w.get("rate_exposed_pct") is not None else "")
                    topic = research.topic_for(exp)
                    if papers and topic:
                        made.append((f"driver:{exp}", 2, "worth_testing", {
                            "exposure": exp, "title": f"{lab.capitalize()}: studied as a trigger",
                            "statement": f"There is published research on {topic[0]}." + seen,
                            "numbers": nums, "papers": papers,
                            "next_step": "Keep logging; it is re-tested every time you open Insights.",
                        }))
                    elif w.get("risk_difference", 0) >= analysis.MIN_RISK_DIFF:
                        made.append((f"driver:{exp}", 3, "weak_signal", {
                            "exposure": exp, "title": f"{lab.capitalize()}: a weak signal in your log",
                            "statement": seen.strip(), "numbers": nums, "papers": [],
                            "next_step": "Worth watching; not enough to act on.",
                        }))
                elif exp in HOW_TO_TRACK:
                    topic = research.topic_for(exp)
                    made.append((f"driver:{exp}", 2 if papers else 3, "not_tracked", {
                        "exposure": exp, "title": f"{lab.capitalize()}: not tracked yet",
                        "statement": (f"There is published research on {topic[0]}, but your log doesn't contain it yet."
                                      if papers and topic else
                                      f"A common trigger for {about} that your log doesn't contain yet."),
                        "numbers": {}, "papers": papers, "next_step": HOW_TO_TRACK[exp],
                    }))

        # long-term patterns worth raising with a clinician (cyclical pain, ulcers with joint pain, irregular cycles)
        for a in (lon or {}).get("attention", []):
            made.append((f"discuss:{a['key']}", 1, "discuss", {
                "kind": "discuss", "exposure": None, "title": a["title"], "statement": a["text"],
                "question": a["question"], "numbers": {}, "papers": _papers(ws, a["topic"]) if a.get("topic") else [],
                "next_step": "Bring it up at your next appointment; the visit report includes it with dates.",
            }))

        confirmed = ws.store.facts(ws.user_id, category="trigger_confirmed")
        for fact in confirmed:
            key = analysis.resolve_exposure(fact.subject, list(tracked)) or fact.subject
            if key in found:
                continue
            made.append((f"driver:{key}", 3, "you_suspect", {
                "exposure": key, "title": f"You suspect {fact.subject.replace('_', ' ')}",
                "statement": f"You told the notebook this is a trigger (memory #{fact.id}); the log doesn't show it "
                             "clearly yet.",
                "numbers": {}, "papers": _papers(ws, key), "fact_id": fact.id,
                "next_step": "Log it consistently on the days it happens so it can be tested.",
            }))

        writes, seen_keys, hyps = [], set(), []
        for key, tier, status, data in made:
            if key in seen_keys:
                continue
            seen_keys.add(key)
            old = existing.get(key)
            if old and old["status"] in USER_STATUSES:
                status = old["status"]
            h = ws.store.upsert_hypothesis(ws.user_id, key, tier, status, data, self.name)
            hyps.append(h)
            if not old or old["tier"] != tier:
                writes.append(f"{'New' if not old else 'Moved'} hypothesis: {data['title']} (tier {tier})")
        for key, old in existing.items():  # no longer produced: keep the history, mark it
            if key not in seen_keys and old["status"] not in USER_STATUSES | {"outdated"}:
                ws.store.set_hypothesis_status(ws.user_id, old["id"], "outdated")
                writes.append(f"Marked outdated: {old['title']}")
        ws.log(self.name, "hypotheses", f"{len(hyps)}", {"tiers": Counter(h["tier"] for h in hyps)})

        names = {1: "Strong: seen in your own record", 2: "Possible: known from studies, not seen in your record yet",
                 3: "Weak: worth keeping an eye on"}
        lines, cites = [], set()
        disc = [h for h in hyps if h.get("kind") == "discuss" and h["status"] != "ruled_out"]
        if disc:
            lines.append("**Worth raising with your doctor**")
            for h in disc:
                c = " ".join(f"[{p['cite']}]" for p in h.get("papers", [])[:2])
                cites |= {p["cite"] for p in h.get("papers", [])[:2]}
                lines.append(f"- {h['title']}. {h['statement']} {c}".rstrip())
        hyps_d = [h for h in hyps if h.get("kind") != "discuss"]
        for tier in (1, 2, 3):
            hs = [h for h in hyps_d if h["tier"] == tier and h["status"] != "ruled_out"]
            if not hs:
                continue
            lines.append(f"**{names[tier]}**")
            for h in hs:
                c = " ".join(f"[{p['cite']}]" for p in h.get("papers", [])[:2])
                cites |= {p["cite"] for p in h.get("papers", [])[:2]}
                lines.append(f"- {h['title']}. {h['statement']} {c}".rstrip())
        if not lines:
            lines.append("No hypotheses yet. They appear once there are about two weeks of entries with a few flares.")
        lines.append("These are leads to test or to raise with your clinician, not a diagnosis.")
        text, flags = narrate(ws, "hypothesis writer", "\n".join(lines), {"hypotheses": hyps}, cites, words=220)
        return AgentOutput(agent=self.name, title="Possible drivers", text=text, writes=writes, flags=flags,
                           data={"hypotheses": hyps})
