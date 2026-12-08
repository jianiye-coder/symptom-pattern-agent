"""Pattern agent: refreshes day context (weather, cycle phase), then runs the statistics engine over
the enriched log: lagged precursor scan (with multiple-comparison control), recent change and
logging progress. The conversational Q&A (`spa.agent.Agent`) is this agent's chat mode and uses
the same enriched entries."""
from __future__ import annotations

from .. import analysis, context
from ..render import render_precursors
from .base import AgentOutput, Workspace


class PatternAgent:
    name = "pattern"

    def scan(self, ws: Workspace, refresh: bool = True) -> AgentOutput:
        writes, ctx = [], {}
        if refresh:
            ctx = context.refresh(ws.store, ws.user_id, ws.today)
            ws.invalidate()
            if ctx.get("weather_days_added"):
                writes.append(f"Added weather for {ctx['weather_days_added']} days")
        entries = ws.entries()
        fd = ws.flare_def()
        res = analysis.find_flare_precursors(entries, fd, ignore=ws.ignored())
        prog = analysis.logging_progress(entries, ws.today)
        change = analysis.recent_change(entries, fd.get("symptom"))
        tracked = sorted(analysis.exposure_series(entries))
        ws.log(self.name, "scan", res["status"],
               {"findings": [f["exposure"] for f in res.get("findings", [])], "tests_run": res.get("tests_run"),
                "context": ctx})
        lines = [render_precursors(res)]
        if prog.get("status") == "ok":
            lines.append(f"Your record spans {prog['span_days']} days ({prog['n_days']} logged). A strong, clean "
                         f"pattern would show up about {prog['detection_chance_pct']}% of the time with this much data.")
        text = "\n".join(x for x in lines if x)
        return AgentOutput(agent=self.name, title="Patterns in your log", text=text, writes=writes,
                           data={"precursors": res, "progress": prog, "recent_change": change,
                                 "tracked_exposures": tracked, "context_refresh": ctx})
