"""Intake agent: turns a free-text day into a structured entry, separates symptoms from possible
triggers, and asks targeted follow-up questions about what's missing or unusual.

Follow-ups are chosen by rules, not by the model, so they are predictable and testable:
missing symptoms / sleep / exertion, a flare day (what was different?), a medication logged for the
first time, stress mentioned without a number, and a period mentioned when cycle tracking is on.
At most three per entry, most useful first. Answers update the same day's entry.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Optional

from .. import analysis, safety
from ..extraction import extract_entry, rule_extract
from ..models import Entry
from .base import AgentOutput, Workspace, fmt_date

MAX_QUESTIONS = 3
STRESS_RE = re.compile(r"\b(stress(ed|ful)?|anxious|anxiety|argument|deadline|overwhelmed)\b", re.I)
PERIOD_RE = re.compile(r"\b(period|menstrua\w*|cramps)\b", re.I)
YES_RE = re.compile(r"^\s*(y|yes|yeah|yep|it did|correct|true)\b", re.I)
NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def merge(old: Optional[Entry], new: Entry) -> Entry:
    """Combine two logs for the same day: new values win, nothing already logged is lost."""
    if old is None:
        return new
    return Entry(
        date=new.date,
        symptoms=old.symptoms | new.symptoms,
        sleep_hours=new.sleep_hours if new.sleep_hours is not None else old.sleep_hours,
        exertion=new.exertion if new.exertion is not None else old.exertion,
        foods=old.foods + [f for f in new.foods if f not in old.foods],
        meds=old.meds + [m for m in new.meds if m not in old.meds],
        notes=" ".join(x for x in (old.notes, new.notes) if x).strip()[:1000],
        raw_text=" / ".join(x for x in (old.raw_text, new.raw_text) if x)[:2000] or None,
        context=old.context | new.context,
    )


def split_symptoms_triggers(e: Entry) -> dict:
    """What the person felt vs. what might have set it off."""
    triggers = []
    if e.exertion is not None and e.exertion >= analysis.HIGH_EXERTION:
        triggers.append(f"high exertion ({e.exertion}/10)")
    if e.sleep_hours is not None and e.sleep_hours < analysis.SHORT_SLEEP:
        triggers.append(f"short sleep ({e.sleep_hours:g} h)")
    if isinstance(e.context.get("stress"), (int, float)) and e.context["stress"] >= analysis.HIGH_STRESS:
        triggers.append(f"high stress ({e.context['stress']}/10)")
    triggers += [f"{f} (food/drink)" for f in e.foods]
    triggers += [f"{m} (med/supplement)" for m in e.meds]
    return {"symptoms": dict(e.symptoms), "possible_triggers": triggers}


class IntakeAgent:
    name = "intake"

    def follow_ups(self, ws: Workspace, e: Entry, text: str, before: list[Entry]) -> list[tuple[str, str]]:
        prof = ws.profile()
        fd = ws.flare_def()
        qs: list[tuple[str, str]] = []
        if not e.symptoms:
            names = ", ".join((prof.get("tracked_symptoms") or ["fatigue", "brain fog"])[:2])
            qs.append(("symptoms", f"How were your main symptoms today, 0 to 10? For example: {names} 4."))
        sev = (e.symptoms.get(fd["symptom"]) if fd.get("symptom") else max(e.symptoms.values(), default=0)) or 0
        if sev >= fd.get("threshold", 7):
            qs.append(("flare_context", "Today counts as a flare. Was anything different in the last two days: "
                                        "a late night, a busy day, travel, an illness, stress, a new food?"))
        seen_meds = {m for x in before for m in x.meds}
        for m in e.meds:
            if before and m not in seen_meds:
                qs.append((f"new_med:{m}", f"This is the first time {m} appears in your log. Did you just start it? "
                                           "Keep logging it daily; after about two weeks the notebook can compare "
                                           "before and after."))
                break
        if e.sleep_hours is None:
            qs.append(("sleep_hours", "How many hours did you sleep last night?"))
        if e.exertion is None:
            qs.append(("exertion", "How physically or mentally demanding was today, 0 to 10?"))
        if STRESS_RE.search(text) and "stress" not in e.context:
            qs.append(("stress", "You mentioned stress. How stressful was today, 0 to 10?"))
        if prof.get("track_cycle") and PERIOD_RE.search(text):
            recent = [s for s in ws.store.cycle_starts(ws.user_id)
                      if 0 <= (e.date - dt.date.fromisoformat(s)).days < 20]
            if not recent:
                qs.append(("cycle_start", "Did your period start today? Answer yes and the notebook will use it "
                                          "to track cycle phase."))
        return qs[:MAX_QUESTIONS]

    def log(self, ws: Workspace, text: str, date: Optional[dt.date] = None) -> AgentOutput:
        date = date or ws.today
        prof = ws.profile()
        extra = tuple(prof.get("tracked_symptoms") or ())
        before = [x for x in ws.store.get_entries(ws.user_id) if x.date < date]
        old = next((x for x in ws.store.get_entries(ws.user_id, date.isoformat(), date.isoformat())), None)
        new, meta = extract_entry(text, date, ws.llm, extra)
        entry = merge(old, new)
        ws.store.upsert_entry(ws.user_id, entry)
        ws.invalidate()
        flags = safety.red_flags(text)
        split = split_symptoms_triggers(entry)
        writes = [f"{'Updated' if old else 'Saved'} the entry for {fmt_date(date)}"]
        asked = []
        if not flags:
            for field, q in self.follow_ups(ws, entry, text, before):
                qid = ws.store.add_question(ws.user_id, date.isoformat(), field, q)
                if qid:
                    asked.append({"id": qid, "field": field, "question": q})
        if asked:
            writes.append(f"Queued {len(asked)} follow-up question{'s' if len(asked) > 1 else ''}")
        ws.log(self.name, "logged_day", date.isoformat(),
               {"backend": meta.get("backend"), "updated": bool(old), "questions": [a["field"] for a in asked]})
        parts = []
        if split["symptoms"]:
            parts.append(", ".join(f"{k.replace('_', ' ')} {v}" for k, v in split["symptoms"].items()))
        if entry.sleep_hours is not None:
            parts.append(f"slept {entry.sleep_hours:g} h")
        if entry.exertion is not None:
            parts.append(f"exertion {entry.exertion}/10")
        lines = [f"Logged {fmt_date(date)}: " + ("; ".join(parts) if parts else "no symptom scores found yet") + "."]
        if split["possible_triggers"]:
            lines.append("Possible triggers noted: " + ", ".join(split["possible_triggers"]) + ".")
        if asked:
            lines.append("A few quick questions:")
            lines += [f"- {a['question']}" for a in asked]
        out = AgentOutput(agent=self.name, title="Intake", text="\n".join(lines), writes=writes,
                          data={"entry": entry.model_dump(mode="json"), "extraction": meta, **split,
                                "questions": asked, "red_flags": flags})
        if flags:
            out.flags.append("red_flag:" + ",".join(flags))
        return out

    def answer(self, ws: Workspace, qid: int, answer: str) -> AgentOutput:
        q = next((x for x in ws.store.questions(ws.user_id) if x["id"] == qid), None)
        if q is None:
            return AgentOutput(agent=self.name, title="Intake", text="That question was already answered.",
                               flags=["no_such_question"])
        date = dt.date.fromisoformat(q["date"])
        old = next(iter(ws.store.get_entries(ws.user_id, q["date"], q["date"])), None) or Entry(date=date)
        field, upd, note = q["field"], {}, ""
        num = NUM_RE.search(answer)
        extra = tuple(ws.profile().get("tracked_symptoms") or ())
        if field == "sleep_hours" and num and 0 <= float(num.group(1)) <= 16:
            upd["sleep_hours"] = float(num.group(1))
        elif field == "exertion" and num and 0 <= float(num.group(1)) <= 10:
            upd["exertion"] = int(float(num.group(1)))
        elif field == "stress" and num and 0 <= float(num.group(1)) <= 10:
            upd["context"] = old.context | {"stress": int(float(num.group(1)))}
        elif field == "symptoms":
            upd["symptoms"] = old.symptoms | rule_extract(answer, extra).symptoms
        elif field == "cycle_start":
            if YES_RE.search(answer):
                ws.store.add_cycle_start(ws.user_id, q["date"])
                note = "Recorded a period start; cycle phase will be added to the analysis."
        else:  # free-text answers: keep the words, and pick up anything structured in them
            ex = rule_extract(answer, extra)
            upd["notes"] = (old.notes + " " + answer.strip()).strip()[:1000]
            upd["foods"] = old.foods + [f for f in ex.foods if f not in old.foods]
            if old.sleep_hours is None and ex.sleep_hours is not None:
                upd["sleep_hours"] = ex.sleep_hours
            if old.exertion is None and ex.exertion is not None:
                upd["exertion"] = ex.exertion
        understood = bool(upd) or bool(note)
        if upd:
            ws.store.upsert_entry(ws.user_id, Entry.model_validate(old.model_dump() | upd))
            ws.invalidate()
        if understood:
            ws.store.close_question(ws.user_id, qid, "answered", answer.strip()[:500])
        ws.log(self.name, "answered" if understood else "unparsed_answer", q["date"], {"field": field})
        text = note or ("Got it, the entry for " + fmt_date(date) + " is updated." if understood
                        else "I couldn't read a number from that. Try something like \"6\" or \"6.5 hours\".")
        return AgentOutput(agent=self.name, title="Intake", text=text,
                           writes=[f"Updated {fmt_date(date)} ({field})"] if understood else [],
                           data={"question": q, "updated": list(upd), "understood": understood})
