"""Orchestrator: decides which specialists handle a message and in what order. Routing is rule-based so
it is predictable, cheap and testable; each specialist reads what the earlier ones wrote to the shared
store (findings -> research -> hypotheses -> plan), and every hand-off is written to the agent log.

Routes
  log       a diary entry ("back ache, tongue blister, slept 5 h")          -> intake (+ outlook)
  research  "what does research say about ..."                              -> pattern -> research
  why       "why do I keep getting ...", "what could be causing ..."        -> pattern -> research -> root_cause
  plan      "what can I do", "make me a plan", "how do I prevent ..."       -> ... -> root_cause -> protocol
  review    "is it working", "how am I doing"                               -> preventive
  report    "what should I tell my doctor"                                  -> pattern -> research -> root_cause
  qa        anything else (statistics questions, memory edits)              -> the tool-calling Q&A agent
Red-flag symptoms always add a seek-care notice first; medication-decision questions go to Q&A, whose
harness refuses to advise.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Optional

from .. import safety
from ..agent import Agent
from ..extraction import rule_extract
from ..llm import LLMClient
from ..memory import MemoryStore
from ..taxonomy import label_of
from .base import AgentOutput, Workspace
from .intake import IntakeAgent
from .longitudinal import LongitudinalAgent
from .pattern import PatternAgent
from .preventive import PreventiveAgent
from .protocol import ProtocolAgent
from .research_agent import ResearchAgent
from .root_cause import CANDIDATES, RootCauseAgent, candidate_topics

# research topics that concern a symptom (for focused "why do I keep getting X?" answers)
SYMPTOM_TOPICS = {
    "mouth_ulcer": ["condition:autoimmune", "med:probiotic"], "joint_pain": ["condition:autoimmune"],
    "pelvic_pain": ["condition:endometriosis", "cycle:irregular"], "period_pain": ["condition:endometriosis"],
    "back_pain": ["condition:endometriosis"], "stomach_pain": ["med:probiotic", "condition:endometriosis"],
    "headache": ["pressure_drop", "cycle:perimenstrual", "short_sleep", "condition:migraine", "food:red wine"],
    "fatigue": ["high_exertion", "condition:me/cfs", "condition:long covid", "short_sleep"],
    "brain_fog": ["high_exertion", "condition:long covid"],
}

QUESTION_START = re.compile(r"^\s*(what|why|how|when|which|who|did|does|do|is|are|can|could|should|would|will|"
                            r"tell|show|explain|give|make|help|forget|remember|for me)\b", re.I)
ROUTES = [
    ("research", re.compile(r"\b(stud(y|ies)|research|evidence|papers?|literature|pubmed|science|scientific)\b", re.I)),
    ("report", re.compile(r"\b(doctor|gp|clinician|appointment|physician|specialist|visit)\b", re.I)),
    ("plan", re.compile(r"\b(what (can|should) i do|plan|protocol|prevent\w*|help me|manage|strateg\w*|experiment)\b",
                        re.I)),
    ("review", re.compile(r"\b(is it working|working|progress|review|how am i doing|stick(ing)? to|adherence)\b"
                          r"|\b(does|do|is|are)\b[\w\s'-]{1,40}\b(help|helps|helping|work|works|doing anything)\b",
                          re.I)),
    ("why", re.compile(r"\b(why|caus\w*|root|drivers?|behind|keep getting|connected|related|linked)\b", re.I)),
]


def route(message: str, extra_symptoms: tuple[str, ...] = ()) -> str:
    m = message.strip()
    if safety.is_med_decision(m):
        return "qa"
    if not m.endswith("?") and not QUESTION_START.match(m):
        ex = rule_extract(m, extra_symptoms)
        if ex.symptoms or ex.sleep_hours is not None or ex.exertion is not None:
            return "log"
    for name, rx in ROUTES:
        if rx.search(m):
            return name
    return "qa"


class Orchestrator:
    def __init__(self, store: MemoryStore, llm: LLMClient):
        self.store, self.llm = store, llm
        self.intake = IntakeAgent()
        self.pattern = PatternAgent()
        self.longitudinal = LongitudinalAgent()
        self.research = ResearchAgent()
        self.root_cause = RootCauseAgent()
        self.protocol = ProtocolAgent()
        self.preventive = PreventiveAgent()
        self.qa = Agent(store, llm)

    def workspace(self, user_id: str, today: Optional[dt.date] = None) -> Workspace:
        return Workspace(self.store, user_id, self.llm, today)

    # -- pipelines -------------------------------------------------------------------
    def analyze(self, ws: Workspace, upto: str = "root_cause", refresh: bool = True) -> list[AgentOutput]:
        """pattern -> longitudinal -> research -> root_cause [-> protocol -> preventive]."""
        outs = [self.pattern.scan(ws, refresh=refresh)]
        scan = outs[0].data["precursors"]
        lon = self.longitudinal.run(ws)
        outs.append(lon)
        # long-term items first: they are what the person most needs evidence for
        supp = [f"med:{r['name']}" for r in ws.profile().get("supplements", [])]
        topics = lon.data.get("research_topics", []) + supp + candidate_topics(ws, scan)
        outs.append(self.research.run(ws, topics))
        if upto == "research":
            return outs
        outs.append(self.root_cause.run(ws, scan, lon.data))
        if upto in ("protocol", "all"):
            outs.append(self.protocol.run(ws, scan))
        if upto == "all":
            outs.append(self.preventive.run(ws))
        return outs

    def focus(self, outs: list[AgentOutput], message: str, ws: Workspace) -> list[AgentOutput]:
        """For "why do I keep getting X?": lead with what the record says about X, drop a trigger scan that found
        nothing (it still fed the research and hypotheses)."""
        sym = [k for k in rule_extract(message, tuple(ws.profile().get("tracked_symptoms") or ())).symptoms]
        by = {o.agent: o for o in outs}
        pat = by.get("pattern")
        keep_pattern = pat is not None and pat.data["precursors"].get("status") == "pattern_found"
        lon = by.get("longitudinal")
        if sym and lon and lon.data.get("status") == "ok":
            s = sym[0]
            row = next((x for x in lon.data["symptoms"] if x["symptom"] == s), None)
            lines = []
            if row is None:
                lines.append(f"{label_of(s).capitalize()} doesn't appear in your record yet.")
            else:
                lines.append(f"**{row['label'].capitalize()}**: {row['days_present']} days, {row['episodes']} separate times "
                             f"between {row['first']} and {row['last']}"
                             + (f", about every {row['typical_gap_days']} days" if row.get("typical_gap_days") else "")
                             + ".")
                for p in lon.data["cooccurrence"]["pairs"]:
                    if s in (p["a"], p["b"]):
                        lines.append(f"{p['labels'][1].capitalize()} turned up within "
                                     f"{lon.data['cooccurrence']['window_days']} days of {p['labels'][0]} on "
                                     f"{p['with_b_nearby']} of {p['episodes_a']} occasions, against {p['chance_pct']}% "
                                     f"on other days.")
                cyc = (lon.data["cycle"].get("perimenstrual") or {}).get("symptoms", [])
                t = next((t for t in cyc if t["symptom"] == s), None)
                if t:
                    lines.append(("It clusters around your periods" if t["cyclic"] else "It isn't linked to your cycle")
                                 + f" ({t['in_window']} of {t['days_present']} days in the window around a period, "
                                   f"vs {t['window_share_pct']}% by chance).")
                trend = {"more_often": "It has become more frequent lately.",
                         "less_often": "It has become less frequent lately.",
                         "steady": "Its frequency has been steady."}.get(row.get("trend"))
                if trend:
                    lines.append(trend)
            lines.append("See the possible drivers and studies below.")
            lon = lon.model_copy(update={"title": f"About {label_of(s)}", "text": "\n".join(lines)})
        rest = [o for o in outs if o.agent not in ("pattern", "longitudinal")]
        if sym:
            rest = [self._narrow(o, sym[0]) for o in rest]
        return ([lon] if lon else []) + rest + ([pat] if keep_pattern else [])

    @staticmethod
    def _narrow(o: AgentOutput, s: str) -> AgentOutput:
        """Keep only the studies and hypotheses that concern symptom `s`."""
        topics = set(SYMPTOM_TOPICS.get(s, [])) | {k for k in CANDIDATES.get(s, [])}
        lab = label_of(s)
        if o.agent == "research":
            ts = [t for t in o.data.get("topics", []) if t["key"] in topics]
            if not ts:
                return o.model_copy(update={"text": f"No studies were looked up specifically for {lab} yet."})
            lines = []
            for t in ts:
                lines.append(f"**{t['label'].capitalize()}**")
                lines += [f"- {p['level'].capitalize()}, {p['year']}: \u201c{p['key_sentence']}\u201d ({p['title']}) "
                          f"[{p['cite']}]" for p in t["papers"][:3]]
            return o.model_copy(update={"text": "\n".join(lines), "data": {"topics": ts}})
        if o.agent == "root_cause":
            hs = [h for h in o.data.get("hypotheses", []) if h.get("exposure") in topics
                  or lab in (h["title"] + " " + h["statement"]).lower()]
            if not hs:
                return o.model_copy(update={"text": f"No hypotheses about {lab} yet."})
            lines = [f"- {h['title']}. {h['statement']} " + " ".join(f"[{p['cite']}]" for p in h.get("papers", [])[:2])
                     for h in hs]
            lines.append("These are leads to test or to raise with your clinician, not a diagnosis.")
            return o.model_copy(update={"text": "\n".join(lines), "data": {"hypotheses": hs}})
        return o

    def checkup(self, user_id: str, today: Optional[dt.date] = None) -> dict:
        ws = self.workspace(user_id, today)
        outs = self.analyze(ws, "all")
        ws.log("orchestrator", "checkup", "all", {"agents": [o.agent for o in outs]})
        return {"route": "checkup", "outputs": [o.model_dump() for o in outs]}

    def handle(self, user_id: str, message: str, history: Optional[list[dict]] = None,
               today: Optional[dt.date] = None, date: Optional[dt.date] = None) -> dict:
        ws = self.workspace(user_id, today)
        r = route(message, tuple(ws.profile().get("tracked_symptoms") or ()))
        outs: list[AgentOutput] = []
        flags = safety.red_flags(message)
        if flags:
            outs.append(AgentOutput(agent="safety", title="Please seek care", text=safety.care_notice(flags),
                                    flags=["red_flag:" + ",".join(flags)]))
        if r == "log":
            outs.append(self.intake.log(ws, message, date))
            if not flags:
                outs.append(self.preventive.run(ws))
        elif r == "research":
            outs += self.analyze(ws, "research")
        elif r in ("why", "report"):
            outs += self.focus(self.analyze(ws, "root_cause"), message, ws)
        elif r == "plan":
            outs += self.analyze(ws, "protocol")
        elif r == "review":
            outs.append(self.preventive.run(ws, message))
        else:
            res = self.qa.run(user_id, message, history)
            outs.append(AgentOutput(agent="pattern", title="Answer", text=res.answer, flags=res.safety_flags,
                                    data=res.model_dump(mode="json")))
        if flags and r != "qa":  # the Q&A harness already prepends the notice itself
            pass
        elif flags and r == "qa":
            outs = outs[1:]
        ws.log("orchestrator", "route", r, {"agents": [o.agent for o in outs], "message_chars": len(message)})
        return {"route": r, "outputs": [o.model_dump() for o in outs]}
