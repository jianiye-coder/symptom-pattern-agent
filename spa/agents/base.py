"""Shared pieces for the specialist agents.

Every specialist follows the same two-step contract:
1. compute: deterministic code reads the shared store, produces structured data and writes its
   results back to the store (each write logged with the agent's name);
2. narrate: optionally, a real LLM rewrites the deterministic draft for readability. The rewrite is
   accepted only if every number is grounded, every citation was actually retrieved and the text
   passes the safety guard; otherwise the draft is shown. With the mock backend the draft is final.
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Any, Optional

from pydantic import BaseModel, Field

from .. import analysis, context, grounding, research, safety
from ..llm import LLMClient
from ..memory import MemoryStore
from ..models import Entry, normalize_name


class AgentOutput(BaseModel):
    agent: str
    title: str
    text: str
    data: dict[str, Any] = Field(default_factory=dict)
    writes: list[str] = Field(default_factory=list)  # what this agent wrote to shared memory, in plain words
    flags: list[str] = Field(default_factory=list)


AGENT_NAMES = {
    "intake": "Intake",
    "pattern": "Pattern",
    "longitudinal": "Long-term view",
    "research": "Research",
    "root_cause": "Possible drivers",
    "protocol": "Plan",
    "preventive": "Review & outlook",
    "safety": "Safety",
    "orchestrator": "Orchestrator",
}


def flare_def_for(store: MemoryStore, user_id: str) -> tuple[dict, list[dict]]:
    """The user's saved flare definition (or the default), plus the fact it came from."""
    from ..agent import valid_threshold

    f = store.preferences(user_id).get("flare_definition")
    thr = valid_threshold(f.value.get("threshold")) if f else None
    if f and thr is not None:
        sym = f.value.get("symptom")
        return ({"symptom": normalize_name(str(sym)) if sym else None, "threshold": thr},
                [{"fact_id": f.id, "statement": f.statement}])
    return dict(analysis.DEFAULT_FLARE), []


def ignored_for(store: MemoryStore, user_id: str) -> list[str]:
    return [f.value.get("exposure") or subj.split(":", 1)[1]
            for subj, f in store.preferences(user_id).items() if subj.startswith("ignore_exposure:")]


class Workspace:
    """One user's view of the shared memory for the duration of a request."""

    def __init__(self, store: MemoryStore, user_id: str, llm: LLMClient, today: Optional[dt.date] = None):
        self.store, self.user_id, self.llm = store, user_id, llm
        self.today = today or dt.date.today()
        self._entries: Optional[list[Entry]] = None

    def entries(self) -> list[Entry]:
        if self._entries is None:
            self._entries = context.enrich(self.store.get_entries(self.user_id), self.store.context(self.user_id))
        return self._entries

    def invalidate(self) -> None:
        self._entries = None

    def profile(self) -> dict:
        return self.store.profile(self.user_id)

    def flare_def(self) -> dict:
        return flare_def_for(self.store, self.user_id)[0]

    def ignored(self) -> list[str]:
        return ignored_for(self.store, self.user_id)

    def log(self, agent: str, action: str, target: str, detail: Optional[dict] = None) -> None:
        self.store.log(self.user_id, agent, action, target, detail)


NARRATE_PROMPT = """You are the {role} in a personal symptom notebook. Rewrite the DRAFT below for the person
it is about: plain, calm, second person, at most {words} words. Rules:
- Use only facts in the DRAFT. Keep every number exactly as written in the DRAFT, or write it as a placeholder
  {{{{T1.path}}}} pointing into DATA (list items numbered from 0).
- Keep citation markers such as [PMID:12345] exactly as they are, next to the claim they support. Never add a
  citation that is not in the DRAFT.
- Never diagnose. Never suggest starting, stopping or changing a medication or dose.
- Say "may", "linked with", "worth testing"; never claim something causes their symptoms."""


def narrate(ws: Workspace, role: str, draft: str, data: dict, allowed_cites: Optional[set[str]] = None,
            words: int = 140) -> tuple[str, list[str]]:
    """LLM rewrite of a deterministic draft, kept only if it passes every check."""
    if getattr(ws.llm, "name", "mock") == "mock" or not draft.strip():
        return draft, []
    messages = [
        {"role": "system", "content": NARRATE_PROMPT.format(role=role, words=words)},
        {"role": "user", "content": f"DRAFT:\n{draft}\n\nDATA:\n{json.dumps(data, default=str)[:6000]}"},
    ]
    try:
        text = ws.llm.complete(messages, tools=None).content or ""
    except Exception as e:  # a provider error must never lose the deterministic answer
        return draft, [f"narration_error:{type(e).__name__}"]
    text, bad_cites = research.check_citations(text, allowed_cites or set())
    missing = [c for c in research.CITE_RE.findall(draft) if f"[{c[0]}:{c[1]}]" not in text]
    g = grounding.check(text, [data, draft], [], {"T1": data})
    if bad_cites or missing or not g["grounded"] or safety.unsafe_spans(g["answer"]):
        return draft, ["narration_rejected"]
    return g["answer"], ["narrated"]


def pct(x: float) -> str:
    return f"{round(100 * x)}%"


def fmt_date(d: str | dt.date) -> str:
    d = dt.date.fromisoformat(d) if isinstance(d, str) else d
    return d.strftime("%a %-d %b")
