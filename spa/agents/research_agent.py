"""Research agent: looks up published studies for the topics the other agents raised (a pattern in
the log, a candidate driver, the person's condition, a supplement they're trying), stores each paper
in shared memory with its real PMID / Semantic Scholar id, and summarizes the evidence with
citations that are checked against what was actually retrieved."""
from __future__ import annotations

import datetime as dt

from .. import research
from .base import AgentOutput, Workspace, narrate

MAX_TOPICS = 6
FRESH_DAYS = 30


class ResearchAgent:
    name = "research"

    def papers_for(self, ws: Workspace, key: str) -> tuple[list[dict], str, str]:
        """Stored papers for a topic if fresh, otherwise a new search (stored for every other agent)."""
        stored = ws.store.evidence(ws.user_id, topic=key)
        t = research.topic_for(key)
        label = t[0] if t else key
        if stored and all((ws.today - dt.date.fromisoformat(p["created_at"][:10])).days < FRESH_DAYS for p in stored):
            return stored, label, "memory"
        res = research.search_topic(key)
        out = []
        for p in res["papers"]:
            eid = ws.store.add_evidence(ws.user_id, key, p["source"], p["ext_id"], p, self.name)
            out.append(p | {"id": eid, "topic": key})
        ws.log(self.name, "search", key, {"origin": res.get("origin"), "n": len(out), "errors": res.get("errors")})
        return out, label, res.get("origin", "live")

    def run(self, ws: Workspace, topics: list[str]) -> AgentOutput:
        seen, keys = set(), []
        for k in topics:
            if k not in seen and research.topic_for(k):
                seen.add(k)
                keys.append(k)
        keys = keys[:MAX_TOPICS]
        blocks, data, writes, cites = [], [], [], set()
        for key in keys:
            papers, label, origin = self.papers_for(ws, key)
            if origin != "memory" and papers:
                writes.append(f"Saved {len(papers)} papers on {label}")
            slim = [{k: p.get(k) for k in ("id", "cite", "title", "year", "venue", "level", "url", "key_sentence",
                                           "authors", "source")} for p in papers]
            data.append({"key": key, "label": label, "origin": origin, "papers": slim})
            if not papers:
                blocks.append(f"**{label.capitalize()}**: no studies with abstracts found.")
                continue
            lines = [f"**{label.capitalize()}** ({len(papers)} {'study' if len(papers) == 1 else 'studies'}):"]
            for p in papers[:3]:
                cites.add(p["cite"])
                lines.append(f"- {p['level'].capitalize()}, {p['year']}: “{p['key_sentence']}” "
                             f"({p['title']}, {p['venue']}) [{p['cite']}]")
            blocks.append("\n".join(lines))
        if not keys:
            text = "Nothing to look up yet: no pattern or candidate driver has been raised."
        else:
            text = "\n\n".join(blocks) + ("\n\nStudies describe groups of people; your own log is what shows whether "
                                          "it applies to you.")
        text, flags = narrate(ws, "research summarizer", text, {"topics": data}, cites, words=220)
        return AgentOutput(agent=self.name, title="What studies say", text=text, writes=writes, flags=flags,
                           data={"topics": data})
