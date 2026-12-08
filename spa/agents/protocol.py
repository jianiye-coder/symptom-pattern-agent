"""Protocol agent: turns the current hypotheses into a personal plan in five layers.

1 Track       what to start logging so open questions can be answered (weather, cycle, stress, gaps)
2 Daily rhythm pacing / sleep rules, only for drivers your own data supports (tier 1)
3 Experiment  one trigger at a time: two weeks avoiding it, then compare (an N-of-1 test)
4 Timing      plan around known risky windows (forecast pressure drops, perimenstrual days)
5 Clinician   questions to bring, and the visit report

Nothing here starts, stops or changes a medication or supplement; those go to layer 5 as questions.
Each item carries a measurable rule so the review agent can check whether it was followed and whether
it helped. Items the person already started keep their status.
"""
from __future__ import annotations

from .. import analysis
from .base import AgentOutput, Workspace, narrate

LAYERS = {1: "Track", 2: "Daily rhythm", 3: "One experiment at a time", 4: "Timing", 5: "With your clinician"}
REVIEW_DAYS = 14
KEEP = {"active", "done", "stopped"}


def _item(key, layer, title, why, instruction, rule=None, hypothesis=None) -> tuple[str, int, dict]:
    return key, layer, {"title": title, "why": why, "instruction": instruction, "rule": rule or {"type": "none"},
                        "hypothesis_key": hypothesis, "review_after_days": REVIEW_DAYS}


class ProtocolAgent:
    name = "protocol"

    def run(self, ws: Workspace, scan: dict) -> AgentOutput:
        hyps = [h for h in ws.store.hypotheses(ws.user_id) if h["status"] not in ("ruled_out", "outdated")]
        prog = analysis.logging_progress(ws.entries(), ws.today)
        items: list[tuple[str, int, dict]] = []

        # 1 Track
        if prog.get("status") != "ok" or prog["coverage_last_14_days_pct"] < 80:
            items.append(_item("track:daily", 1, "Log every day, even the good days",
                               "Gaps hide patterns, and a day with nothing to report is data too.",
                               "Use “Nothing unusual today” on quiet days; it takes one tap.",
                               {"type": "coverage", "target_pct": 85}))
        for h in hyps:
            if h["status"] == "not_tracked":
                items.append(_item(f"track:{h['exposure']}", 1, f"Start tracking {analysis.exposure_label(h['exposure'])}",
                                   h["statement"], h["next_step"], {"type": "none"}, h["key"]))

        tier1 = [h for h in hyps if h["tier"] == 1 and h.get("kind") != "discuss"]
        discuss = [h for h in hyps if h.get("kind") == "discuss"]
        for h in tier1:
            exp = h["exposure"]
            if exp == "high_exertion":
                items.append(_item("rhythm:exertion_cap", 2, "Keep days below 7/10 effort, and rest after a big day",
                                   h["statement"], "Aim to keep effort at 6/10 or less. If a day goes higher, plan the "
                                   "next one or two days lighter.", {"type": "max", "field": "exertion", "value": 6},
                                   h["key"]))
            elif exp == "short_sleep":
                items.append(_item("rhythm:sleep_window", 2, "Protect a 7-hour sleep window", h["statement"],
                                   "Keep a fixed bedtime that allows at least 7 hours in bed.",
                                   {"type": "min", "field": "sleep_hours", "value": 7}, h["key"]))
            elif exp == "high_stress":
                items.append(_item("rhythm:stress", 2, "Build in a recovery block on stressful days", h["statement"],
                                   "On days you'd rate 7+ for stress, schedule 20 minutes of something restful.",
                                   {"type": "max", "field": "context.stress", "value": 6}, h["key"]))
            elif exp.startswith("food:"):
                food = exp.split(":", 1)[1]
                items.append(_item(f"experiment:avoid:{food}", 3, f"Two weeks without {food}", h["statement"],
                                   f"Leave out {food} for 14 days and keep logging. Then the notebook compares flare "
                                   "days with the weeks before. Reintroduce it afterwards to confirm.",
                                   {"type": "avoid", "item": food}, h["key"]))
            elif exp == "pressure_drop":
                items.append(_item("timing:pressure", 4, "Lighter plans on pressure-drop days", h["statement"],
                                   "The outlook warns you the day before a forecast drop. Keep that day lighter and "
                                   "have your usual relief plan ready.", {"type": "none"}, h["key"]))
            elif exp == "cycle:perimenstrual":
                items.append(_item("timing:cycle", 4, "Plan around the days before and after your period",
                                   h["statement"], "Keep the 2 days before and 3 days after a period starts lighter; "
                                   "the outlook flags them.", {"type": "none"}, h["key"]))
            elif exp.startswith("med:"):
                items.append(_item(f"clinician:{exp}", 5, f"Ask about {exp.split(':', 1)[1]}", h["statement"],
                                   "Bring this to your clinician; the notebook won't advise changing any medication or "
                                   "supplement.", {"type": "none"}, h["key"]))
        # keep the plan small: one experiment at a time
        exps = [i for i in items if i[1] == 3]
        items = [i for i in items if i[1] != 3] + exps[:1]

        # 5 Clinician, always
        qs = [h["question"] for h in discuss if h.get("question")]
        qs += [f"In my log, {h['title'][0].lower() + h['title'][1:]}. Is that worth looking into?" for h in tier1[:3]]
        qs += [f"Studies link {analysis.exposure_label(h['exposure'])} with symptoms like mine. Is it relevant for me?"
               for h in hyps if h["tier"] == 2][:2]
        items.append(_item("clinician:visit", 5, "Bring the visit report to your next appointment",
                           "A one-page summary of your record, patterns and flagged days.",
                           "Open “Visit report”, print it or save it as PDF.", {"type": "none"}))
        writes, plan = [], []
        existing = {i["key"]: i for i in ws.store.interventions(ws.user_id)}
        for key, layer, data in items:
            old = existing.get(key)
            status = old["status"] if old and old["status"] in KEEP else "suggested"
            iv = ws.store.upsert_intervention(ws.user_id, key, layer, status, data | ({"questions": qs} if key ==
                                                                                       "clinician:visit" else {}),
                                              self.name)
            plan.append(iv)
            if not old:
                writes.append(f"Suggested: {data['title']}")
        ws.log(self.name, "plan", str(len(plan)), {"keys": [p["key"] for p in plan]})
        lines = []
        for layer in sorted(LAYERS):
            ps = [p for p in plan if p["layer"] == layer]
            if ps:
                lines.append(f"**{layer}. {LAYERS[layer]}**")
                lines += [f"- {p['title']}{' (in progress)' if p['status'] == 'active' else ''}: {p['instruction']}"
                          for p in ps]
        if qs:
            lines.append("Questions to bring:\n" + "\n".join(f"- {q}" for q in qs))
        lines.append("Nothing here changes a medication or supplement; that stays between you and your clinician.")
        text, flags = narrate(ws, "plan writer", "\n".join(lines), {"plan": plan}, set(), words=220)
        return AgentOutput(agent=self.name, title="Your plan", text=text, writes=writes, flags=flags,
                           data={"plan": plan, "layers": LAYERS, "questions": qs})
