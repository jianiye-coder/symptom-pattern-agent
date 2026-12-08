"""Long-term-view agent: organizes scattered, occasional symptoms across months (recurrence, symptoms
that come together, links to the menstrual cycle, body systems involved) and raises combinations worth
mentioning to a clinician. Its attention items tell the research agent which topics to look up."""
from __future__ import annotations

from .. import longitudinal
from .base import AgentOutput, Workspace, fmt_date, narrate


class LongitudinalAgent:
    name = "longitudinal"

    def run(self, ws: Workspace) -> AgentOutput:
        r = longitudinal.analyze(ws.entries(), ws.store.cycle_starts(ws.user_id))
        if r.get("status") != "ok":
            return AgentOutput(agent=self.name, title="Long-term view", text="Nothing logged yet.", data=r)
        topics = [a["topic"] for a in r["attention"] if a.get("topic")]
        episodic = [s for s in r["symptoms"] if not s["constant"]]
        systems = r["systems"]["by_system"]
        lines = [f"Over {r['span_days']} days you logged {r['logged_days']} ({r['quiet_days']} with nothing notable). "
                 f"{len(episodic)} symptoms came and went, across {len(systems)} body systems."]
        rec = [s for s in episodic if s["episodes"] >= 2][:5]
        if rec:
            lines.append("Most recurrent: " + "; ".join(
                f"{s['label']} ({s['episodes']} times" + (f", about every {s['typical_gap_days']} days"
                                                          if s.get("typical_gap_days") else "") + ")" for s in rec) + ".")
        for p in r["cooccurrence"]["pairs"][:3]:
            lines.append(f"{p['labels'][1].capitalize()} turned up within {r['cooccurrence']['window_days']} days of "
                         f"{p['with_b_nearby']} of {p['episodes_a']} {p['labels'][0]} episodes, against "
                         f"{p['chance_pct']}% on other days (adjusted p {p['p_adjusted']}).")
        cyc = r["cycle"]
        if cyc.get("status") == "ok" and cyc.get("median_length"):
            lines.append(f"Cycles: {cyc['n_starts'] - 1} measured, {cyc['shortest']} to {cyc['longest']} days "
                         f"(typical {cyc['median_length']:g}); {cyc.get('regularity', '').replace('_', ' ')}.")
        elif cyc.get("status") == "not_enough_cycles":
            lines.append(cyc["note"])
        if r["attention"]:
            lines.append("Worth raising with a clinician:")
            lines += [f"- {a['title']}: {a['text']}" for a in r["attention"]]
        lines.append(r["caveats"][0])
        ws.log(self.name, "analyze", f"{len(episodic)} symptoms",
               {"pairs": [[p["a"], p["b"]] for p in r["cooccurrence"]["pairs"]],
                "attention": [a["key"] for a in r["attention"]], "last": r["last_date"]})
        text, flags = narrate(ws, "long-term summarizer", "\n".join(lines), {"analysis": r}, set(), words=200)
        return AgentOutput(agent=self.name, title="Long-term view", text=text, flags=flags,
                           data=r | {"research_topics": topics,
                                     "period": f"{fmt_date(r['first_date'])} to {fmt_date(r['last_date'])}"})
